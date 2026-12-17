"""STEP 1 verification for the combined stateful streaming encoder graph.

1) Build combined graph in memory (bytes), onnx.checker inside build.
2) Single-shot exactness vs original encoder.int8.onnx on real LibriSpeech audio
   (cache_len=0, empty past, sub_start=0, conv_state=0, all-False attn_mask):
   expect bit-exact 0.0.
3) Streaming smoke on the same utterance (Q=16, L=32, chunk_full): emitted frame
   count == ceil(T_mel/8), incremental TDT text == batch TDT on stitched frames.
"""
import gc
import io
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


def load_libri_utts(specs):
    """specs: [(parquet_name, row_index)] -> list of dict(text, mel, dur_s)"""
    import pyarrow.parquet as pq
    import soundfile as sf

    out = []
    for fname, ridx in specs:
        pf = pq.ParquetFile(cl.LIBRI_DIR / fname)
        g = 0
        got = None
        for batch in pf.iter_batches(batch_size=4, columns=["audio", "text"]):
            if g <= ridx < g + batch.num_rows:
                j = ridx - g
                raw = batch.column("audio")[j].as_py()
                b = raw["bytes"] if isinstance(raw, dict) else raw
                x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x[:, 0]
                assert sr == 16000
                x = np.asarray(x, dtype=np.float32)
                got = {"text": batch.column("text")[j].as_py(), "mel": cl.mel_frontend(x),
                       "dur_s": len(x) / 16000.0, "x": x}
                break
            g += batch.num_rows
        assert got is not None
        out.append(got)
    return out


def main():
    t_start = time.time()
    res = {"steps": {}}
    # use two real Libri utterances: test-clean row 0 and test-other row 0 (stride sampling starts at row 0)
    specs = [("test.clean.parquet", 0), ("test.other.parquet", 0)]
    print("[verify] loading 2 Libri utterances + mel frontend ...", flush=True)
    utts = load_libri_utts(specs)
    for i, u in enumerate(utts):
        print(f"  utt{i}: dur={u['dur_s']:.2f}s mel={u['mel'].shape} frames={(u['mel'].shape[1]+7)//8} text={u['text'][:50]!r}", flush=True)

    # ---- 1) original encoder single-shot refs (one session, then free)
    refs = []
    t0 = time.time()
    s_orig = cl.make_session(str(cl.ORIG_ENC), threads=2, arena=True)
    for u in utts:
        T_mel = u["mel"].shape[1]
        outs = s_orig.run(None, {"audio_signal": np.ascontiguousarray(u["mel"][None]),
                                 "length": np.array([T_mel], dtype=np.int64)})
        refs.append(outs[0].copy())
        print(f"[verify] orig out shape {outs[0].shape} enc_len {outs[1].tolist()}", flush=True)
    del s_orig
    gc.collect()
    print(f"[verify] original session done in {time.time()-t0:.1f}s", flush=True)

    # ---- 2) build combined graph in memory
    t0 = time.time()
    b = cl.build_bytes(static_calib=None, verbose=True)
    build_s = time.time() - t0
    res["build_s"] = round(build_s, 1)
    res["combined_bytes_mb"] = round(len(b) / 1e6, 1)
    print(f"[verify] combined bytes built in {build_s:.1f}s", flush=True)

    t0 = time.time()
    s = cl.make_session(b, threads=2, arena=True)
    del b
    gc.collect()
    res["session_create_s"] = round(time.time() - t0, 1)
    print(f"[verify] combined ORT session created in {res['session_create_s']}s; "
          f"inputs={len(s.get_inputs())} outputs={len(s.get_outputs())}", flush=True)

    def max_stats(a, b_):
        d = np.abs(a.astype(np.float64) - b_.astype(np.float64))
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                "bit_exact": bool(np.array_equal(a, b_))}

    streamer = cl.CombinedStreamer(s, tdt=None)
    oneshot = []
    for i, (u, ref) in enumerate(zip(utts, refs)):
        mel = u["mel"]
        T = (mel.shape[1] + 7) // 8
        feeds = {
            "audio_signal": np.ascontiguousarray(mel[None]),
            "length": np.array([mel.shape[1]], dtype=np.int64),
            "sub_start": np.array([0], dtype=np.int64),
            "attn_mask": np.zeros((1, 1, T, T), dtype=np.bool_),
            "cache_len": np.array(0, dtype=np.int64),
        }
        for k in range(cl.NL):
            feeds[f"conv_state_{k}"] = np.zeros((1, 1024, 4), dtype=np.float32)
            feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
            feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
        t0 = time.time()
        outs = s.run(None, feeds)
        dt = time.time() - t0
        d = dict(zip(streamer.out_names, outs))
        o = d["outputs"]
        st = max_stats(o, ref)
        shapes_ok = all(d[f"present_key_{k}"].shape == (1, 8, 128, T) and
                        d[f"present_value_{k}"].shape == (1, 8, T, 128) and
                        d[f"conv_state_next_{k}"].shape == (1, 1024, 4) for k in range(cl.NL))
        row = {"utt": i, "dur_s": round(u["dur_s"], 3), "T_mel": int(mel.shape[1]), "T_frames": int(T),
               "out_shape": list(o.shape), "encoded_lengths": [int(x) for x in d["encoded_lengths"]],
               "vs_orig": st, "shapes_ok": bool(shapes_ok), "orig_run_s": round(dt, 3)}
        oneshot.append(row)
        print(f"[verify] one-shot utt{i}: {st} enc_len={row['encoded_lengths']} shapes_ok={shapes_ok} ({dt:.2f}s)", flush=True)
        del feeds, outs, d, o
        gc.collect()
    res["oneshot_vs_orig"] = oneshot

    # ---- 3) streaming smoke + incremental TDT == batch TDT
    tdt = cl.TDTDecoder(threads=2)
    streamer = cl.CombinedStreamer(s, tdt=tdt)
    u = utts[0]
    T_mel = u["mel"].shape[1]
    t0 = time.time()
    r = streamer.run(u["mel"], Q=16, L=32, mask_mode="chunk_full", decode=True, collect_frames=True)
    wall = time.time() - t0
    enc_frames = r.pop("enc_frames")
    batch_text, batch_joins = cl.batch_tdt(tdt, enc_frames)
    smoke = {
        "dur_s": round(u["dur_s"], 3), "T_mel": int(T_mel), "frames": int(r["frames"]),
        "expected_frames": int((T_mel + 7) // 8), "n_chunks": int(r["n_chunks"]),
        "chunk_s": [round(x["enc_s"], 4) for x in r["rows"]],
        "chunk_T_new": [x["T_new"] for x in r["rows"]],
        "chunk_mel_window": [x["mel_window"] for x in r["rows"]],
        "chunk_sub_start": [x["sub_start"] for x in r["rows"]],
        "chunk_T_total": [x["T_total"] for x in r["rows"]],
        "chunk_masked_frac": [round(x["masked_frac"], 4) for x in r["rows"]],
        "enc_s": round(r["enc_s"], 4), "dec_s": round(r["dec_s"], 4), "wall_s": round(wall, 4),
        "enc_rtf": round(r["enc_s"] / u["dur_s"], 4),
        "incremental_text": r["text"], "batch_text": batch_text,
        "incremental_equals_batch": bool(r["text"] == batch_text),
        "n_tokens": r["n_tokens"], "n_joins": r["n_joins"], "batch_joins": int(batch_joins),
        "ref": u["text"],
    }
    res["stream_smoke"] = smoke
    print(f"[verify] stream smoke: frames={smoke['frames']}/{smoke['expected_frames']} chunks={smoke['n_chunks']} "
          f"enc_s={smoke['enc_s']} dec_s={smoke['dec_s']} inc==batch={smoke['incremental_equals_batch']}", flush=True)
    print(f"[verify] hyp: {smoke['incremental_text']}", flush=True)
    print(f"[verify] ref: {smoke['ref']}", flush=True)

    (OUT / "verify_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[verify] wrote {OUT / 'verify_results.json'} total {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
