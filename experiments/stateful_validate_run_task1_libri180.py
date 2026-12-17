"""Task 1c: LibriSpeech 180-clip benchmark subset (test-clean 120 + test-other 60, stride sample
identical to bench_libri.py / results/libri_bench_direct.json) for U24 (primary) and U16.
Same whole-utterance per-feature norm mel frontend / harness as combined_stream, threads=2,
frost.wer marks-kept normaliser, incremental greedy TDT. Temp only; checkpointed per config."""
from __future__ import annotations

import gc
import json
import sys
import time

import sv_lib as sv  # noqa: E402

OUT = sv.SV / "task1_libri180.json"


def main():
    sv.set_log("task1_libri180.log")
    out = {"threads": 2, "arena": True, "model": "combined lookahead_q=16 (built in memory bytes)",
           "subset": "LibriSpeech test-clean 120 (stride 21 start 0) + test-other 60 (stride 48 start 0) = 180 clips; "
                     "loader combined_lib.load_libri_mels(clean_n=120, other_n=60) = bench_libri.py subset "
                     "(audio_s clean 836.8 / other 372.9 matches results/libri_bench_direct.json)",
           "normalizer": "sherpa_logmel(128) + whole-utterance per-feature population norm (combined_lib.mel_frontend)",
           "wer_normalizer": "frost.wer normaliser (marks kept), corpus WER/CER; greedy incremental TDT"}
    t_all = time.time()
    t0 = time.time()
    data = sv.cl.load_libri_mels(clean_n=120, other_n=60, verbose=True)
    sv.log(f"mels ready in {time.time()-t0:.1f}s")
    items = []
    for sname in ("test-clean", "test-other"):
        for r in data[sname]:
            items.append({"set": sname, "idx": r["idx"], "ref": r["text"], "mel": r["mel"], "dur_s": r["dur_s"]})
    out["data_audio_s"] = {s: round(sum(r["dur_s"] for r in data[s]), 2) for s in data}
    del data
    gc.collect()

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
        out.setdefault("configs", {})
        for key in ("U24", "U16"):
            cfg = sv.CFG[key]
            sv.log(f"=== {key}: {cfg}")
            t0 = time.time()
            r = sv.evaluate_items(streamer, tdt, items, cfg, key, heartbeat_cb=sv.ec.heartbeat, parity=True,
                                  progress_every=10)
            r["eval_s"] = round(time.time() - t0, 1)
            out["configs"][key] = r
            sv.save_json(OUT, out)
            sv.log(f"=== {key} done in {r['eval_s']}s saved {OUT}")
            sv.ec.heartbeat()
        del sess, streamer, tdt
        gc.collect()
        sv.log(f"all done total {time.time()-t_all:.1f}s")
    finally:
        sv.ec.release_lock()


if __name__ == "__main__":
    main()
