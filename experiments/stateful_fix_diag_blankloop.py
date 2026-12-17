"""Test whether TDT truncations are a predictor-state blank-loop attractor: take streamed encoder
frames of failing cases, decode the tail from a fresh predictor state and test a simple blank-run
state-reset guard in incremental greedy TDT. Dynamic DQL session. Saves diag_blankloop.json."""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

import fix_lib as fx  # noqa: E402
sv = fx.sv
OUT = fx.SV / "diag_blankloop.json"


def decode_incremental_reset(tdt, frames, chunk=16, thr_frames=None, retries=1, trace=False):
    """Greedy incremental TDT (same rules as combined_lib.IncrementalTDT) with optional blank-run
    state reset: if cumulative blank audio span since last non-blank token reaches thr_frames, reset
    predictor (dec_out, states) to the BLANK-initial state and re-evaluate the current frame."""
    states = [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]
    dec_out, states = tdt.run_dec(tdt.BLANK, states)
    tf = 0
    next_frame = 0
    n_frames = 0
    pieces = []
    tr = []
    joins = 0
    resets = 0
    blank_span = 0
    for a in range(0, len(frames), chunk):
        cf = np.ascontiguousarray(frames[a:a + chunk], dtype=np.float32)
        start = n_frames
        n_frames += len(cf)
        while next_frame < n_frames:
            t = next_frame
            tries = 0
            while True:
                enc_f = np.ascontiguousarray(cf[t - start].reshape(1, 1024, 1))
                logits = tdt.join(enc_f, dec_out)
                joins += 1
                y = int(np.argmax(logits[:1025]))
                skip = int(np.argmax(logits[1025:1030]))
                if y != tdt.BLANK:
                    pieces.append(tdt.tokens[y])
                    tr.append({"frame": t, "token": y})
                    dec_out, states = tdt.run_dec(y, states)
                    tf += 1
                    blank_span = 0
                break
            if skip > 0:
                tf = 0
            if tf >= 5:
                tf = 0
                skip = 1
            if y == tdt.BLANK and skip == 0:
                tf = 0
                skip = 1
            if y == tdt.BLANK and thr_frames:
                blank_span += skip
                if blank_span >= thr_frames:
                    # reset predictor to blank-init and retry this frame with fresh state
                    resets += 1
                    blank_span = 0
                    tf = 0
                    states = [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]
                    dec_out, states = tdt.run_dec(tdt.BLANK, states)
                    # do not advance this frame; re-evaluate with fresh predictor state
                    for _ in range(retries):
                        enc_f = np.ascontiguousarray(cf[t - start].reshape(1, 1024, 1))
                        logits = tdt.join(enc_f, dec_out)
                        joins += 1
                        y = int(np.argmax(logits[:1025]))
                        skip = int(np.argmax(logits[1025:1030]))
                        if y != tdt.BLANK:
                            pieces.append(tdt.tokens[y])
                            tr.append({"frame": t, "token": y})
                            dec_out, states = tdt.run_dec(y, states)
                            tf += 1
                            blank_span = 0
                            if skip > 0:
                                tf = 0
                            break
                        # still blank: try next frame normally
                        if skip == 0:
                            skip = 1
                        if skip > 0:
                            tf = 0
                        break
            next_frame = t + skip
    text = "".join(pieces).replace("\u2581", " ").strip()
    return {"text": text, "n_tokens": len(pieces), "joins": joins, "resets": resets}


def main():
    fx.set_log("diag_blankloop.log")
    out = {}
    clips = {it["idx"]: it for it in fx.load_clean_rows([1455, 1008, 258, 1701, 1533, 567, 1029, 0])}
    sv.ec.acquire_lock()
    try:
        t0 = time.time()
        b = sv.cl.build_bytes(verbose=True, lookahead_q=16)
        sv.ec.heartbeat()
        sess = sv.cl.make_session(b, threads=2, arena=True)
        del b; gc.collect()
        tdt = sv.cl.TDTDecoder(threads=2)
        streamer = sv.cl.CombinedStreamer(sess, tdt=tdt)
        sv.log(f"session built {round(time.time()-t0,1)}s")

        cases = [
            ("1455_L128_s128_A24", 1455, dict(L=128, lookahead=24, cache_window=128)),
            ("1008_L32_full_A24", 1008, dict(L=32, lookahead=24, cache_window=None)),
            ("258_L64_full_A24", 258, dict(L=64, lookahead=24, cache_window=None)),
            ("1701_U16_L32_A16", 1701, dict(L=32, lookahead=16, cache_window=None)),
            ("1533_U16_L32_A16", 1533, dict(L=32, lookahead=16, cache_window=None)),
            ("567_U16_L32_A16", 567, dict(L=32, lookahead=16, cache_window=None)),
            ("1029_U16_L32_A16", 1029, dict(L=32, lookahead=16, cache_window=None)),
            ("control_0_L32_A24", 0, dict(L=32, lookahead=24, cache_window=None)),
        ]
        R = {}
        for name, idx, kw in cases:
            sv.ec.heartbeat()
            it = clips[idx]
            r = fx.run_stream(streamer, it["mel"], Q=16, decode=True, collect_frames=True, **kw)
            frames = r["enc_frames"]
            # find collapse start: first chunk of trailing zero-token run
            ct = r["chunk_tokens"]
            coll_chunk = None
            # trailing zeros
            ci = len(ct)
            while ci > 0 and ct[ci - 1] == 0:
                ci -= 1
            if ci < len(ct):
                # collapse chunk = ci (first zero after last token? but chunks may have zero inside normally)
                # use first zero-token chunk after which total tokens in remaining < small
                coll_chunk = ci
            rec = {"idx": idx, "dur_s": round(it["dur_s"], 3), "n_tokens": r["n_tokens"], "chunk_tokens": ct,
                   "base_wer": round(sv.wer(it["ref"], r["text"]), 4), "text": r["text"], "collapse_chunk": coll_chunk}
            # fresh-state decode of tail from chunk boundary before trailing zeros
            if coll_chunk is not None:
                cf_mel = coll_chunk * 16
                tail = frames[cf_mel * 8:] if False else frames[cf_mel:]
                tail_text, tail_joins = sv.cl.batch_tdt(tdt, tail)
                rec["tail_start_frame"] = int(cf_mel)
                rec["tail_fresh_text"] = tail_text
                rec["tail_fresh_tokens"] = len(tail_text.split())
            # reset guard at various thresholds
            G = {}
            for thr in (8, 12, 16, 24, 32):
                g = decode_incremental_reset(tdt, frames, chunk=16, thr_frames=thr)
                G[f"thr{thr}"] = {"tokens": g["n_tokens"], "resets": g["resets"], "wer": round(sv.wer(it["ref"], g["text"]), 4),
                                  "text": g["text"]}
            rec["guard"] = G
            R[name] = rec
            sv.log(f"  {name}: base tokens={r['n_tokens']} wer={rec['base_wer']:.3f} chunks={ct} collapse_chunk={coll_chunk}")
            if coll_chunk is not None:
                sv.log(f"     tail fresh from frame {cf_mel}: tokens={len(tail_text.split())} text={tail_text[:100]!r}")
            for thr in (8, 16, 32):
                g = G[f"thr{thr}"]
                sv.log(f"     guard thr={thr}: tokens={g['tokens']} resets={g['resets']} wer={g['wer']:.3f} text={g['text'][:80]!r}")
        out["cases"] = R
        fx.sv.save_json(OUT, out)
        del sess, streamer, tdt; gc.collect()
        sv.log("diag_blankloop done")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
