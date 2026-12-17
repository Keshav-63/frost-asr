"""Matched whole-file baselines on the same Libri subset with the manual sherpa_logmel + TDT harness
(same frontend/decode as eval_combined.py), using the combined graph in single-shot mode:
  - whole: single-shot, all-False mask (equivalent to original encoder.int8.onnx; verified 0.0)
  - blockmask: single-shot with block-chunk mask (Q=16,L=32,chunk-full) equivalent to lookahead streaming
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
OUT = TMP / "combined_stream"
sys.path.insert(0, str(OUT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import combined_lib as cl
from frost.wer import corpus_wer, corpus_cer
import eval_combined as ec


def oneshot_mask(T, kind, Q=16, L=32):
    q = np.arange(T)[:, None]
    k = np.arange(T)[None, :]
    if kind == "whole":
        allow = np.ones((T, T), dtype=bool)
    elif kind == "blockmask":
        cs = (q // Q) * Q
        ce = np.minimum(cs + Q, T)
        allow = (k >= cs - L) & (k < ce)
    elif kind == "sliding":
        allow = (k >= q - L) & (k <= q)
    else:
        raise ValueError(kind)
    return (~allow)[None, None, :, :].astype(np.bool_)


def main():
    out_path = OUT / "eval_baseline.json"
    data = cl.load_libri_mels(verbose=True)
    ec.acquire_lock()
    res = {"threads": 2, "variants": {}}
    try:
        b = cl.build_bytes(static_calib=None, verbose=True)
        sess = cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        names = [o.name for o in sess.get_outputs()]
        tdt = cl.TDTDecoder(threads=2)
        base_feeds = {}
        for kind in ("whole", "blockmask"):
            ec.heartbeat()
            per_set = {}
            for sname in ("test-clean", "test-other"):
                utts = []
                for r in data[sname]:
                    mel = r["mel"]
                    T = (mel.shape[1] + 7) // 8
                    feeds = {
                        "audio_signal": np.ascontiguousarray(mel[None]),
                        "length": np.array([mel.shape[1]], dtype=np.int64),
                        "sub_start": np.array([0], dtype=np.int64),
                        "attn_mask": oneshot_mask(T, kind),
                        "cache_len": np.array(0, dtype=np.int64),
                    }
                    for k in range(cl.NL):
                        feeds[f"conv_state_{k}"] = np.zeros((1, 1024, 4), dtype=np.float32)
                        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
                        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
                    t0 = time.perf_counter()
                    outs = sess.run(None, feeds)
                    enc_s = time.perf_counter() - t0
                    d = dict(zip(names, outs))
                    fr = np.ascontiguousarray(d["outputs"][0].T)
                    t1 = time.perf_counter()
                    hyp, joins = cl.batch_tdt(tdt, fr)
                    dec_s = time.perf_counter() - t1
                    utts.append({"set": sname, "idx": r["idx"], "dur_s": round(r["dur_s"], 4), "frames": int(T),
                                 "enc_s": round(enc_s, 5), "dec_s": round(dec_s, 5), "n_joins": int(joins),
                                 "ref": r["text"], "hyp": hyp})
                    del feeds, outs, d, fr
                refs = [u["ref"] for u in utts]
                hyps = [u["hyp"] for u in utts]
                audio_s = sum(u["dur_s"] for u in utts)
                enc_s = sum(u["enc_s"] for u in utts)
                dec_s = sum(u["dec_s"] for u in utts)
                summary = {"n": len(utts), "wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
                           "audio_s": round(audio_s, 2), "enc_s": round(enc_s, 2), "dec_s": round(dec_s, 2),
                           "enc_rtf": round(enc_s / audio_s, 4), "end2end_rtf": round((enc_s + dec_s) / audio_s, 4),
                           "frames": int(sum(u["frames"] for u in utts))}
                per_set[sname] = {"summary": summary, "utts": utts}
                ec.log(f">>> baseline {kind} {sname}: {summary}")
            res["variants"][kind] = per_set
            out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        del sess, tdt
        gc.collect()
    finally:
        ec.release_lock()
    ec.log("baseline done")


if __name__ == "__main__":
    main()
