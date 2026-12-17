"""Diagnostic 3: same as diag2 but with the TV-calibrated static-DQL patch (all 223 DQLs fixed)."""
import gc
import io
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
from frost.wer import wer as uwer


def load_rows(parquet, idxs):
    import pyarrow.parquet as pq
    import soundfile as sf
    pf = pq.ParquetFile(cl.LIBRI_DIR / parquet)
    want = set(idxs)
    out = {}
    g = 0
    for batch in pf.iter_batches(batch_size=4, columns=["audio", "text"]):
        for j in range(batch.num_rows):
            if g + j in want:
                raw = batch.column("audio")[j].as_py()
                b = raw["bytes"] if isinstance(raw, dict) else raw
                x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x[:, 0]
                x = np.asarray(x, dtype=np.float32)
                out[g + j] = {"text": batch.column("text")[j].as_py(), "mel": cl.mel_frontend(x),
                              "dur_s": len(x) / 16000.0}
        g += batch.num_rows
        if g > max(want):
            break
    return [out[i] for i in idxs]


def oneshot_mask(T, kind, Q=16, L=32):
    q = np.arange(T)[:, None]
    k = np.arange(T)[None, :]
    if kind == "full":
        allow = np.ones((T, T), dtype=bool)
    elif kind == "block_chunk_full":
        cs = (q // Q) * Q
        ce = np.minimum(cs + Q, T)
        allow = (k >= cs - L) & (k < ce)
    elif kind == "sliding":
        allow = (k >= q - L) & (k <= q)
    else:
        raise ValueError(kind)
    return (~allow)[None, None, :, :].astype(np.bool_)


def one_shot(sess, names, mel, mask):
    feeds = {"audio_signal": np.ascontiguousarray(mel[None]), "length": np.array([mel.shape[1]], dtype=np.int64),
             "sub_start": np.array([0], dtype=np.int64), "attn_mask": mask,
             "cache_len": np.array(0, dtype=np.int64)}
    for k in range(cl.NL):
        feeds[f"conv_state_{k}"] = np.zeros((1, 1024, 4), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    outs = sess.run(None, feeds)
    d = dict(zip(names, outs))
    return d["outputs"][0].T.copy()


def main():
    utts = load_rows("test.clean.parquet", [0, 61, 93]) + load_rows("test.other.parquet", [0])
    b = cl.build_bytes(static_calib=cl.DQL_TV_CALIB, verbose=True)
    sess = cl.make_session(b, threads=2, arena=True)
    del b
    gc.collect()
    tdt = cl.TDTDecoder(threads=2)
    streamer = cl.CombinedStreamer(sess, tdt=tdt)
    names = streamer.out_names

    for ui, u in enumerate(utts):
        mel = u["mel"]
        T = (mel.shape[1] + 7) // 8
        print(f"\n=== utt{ui} dur={u['dur_s']:.2f}s T={T} ref={u['text']!r}", flush=True)
        refs = {}
        for kind in ("full", "block_chunk_full", "sliding"):
            fr = one_shot(sess, names, mel, oneshot_mask(T, kind, Q=16, L=32))
            txt = cl.batch_tdt(tdt, fr)[0]
            refs[kind] = fr
            print(f"  STATIC ONE-SHOT {kind:18s}: text={txt!r} wer={uwer(u['text'], txt):.3f}", flush=True)
        for cfg in ({"Q": 16, "L": 32, "mask_mode": "chunk_full"}, {"Q": 16, "L": 32, "mask_mode": "sliding"},
                    {"Q": 8, "L": 32, "mask_mode": "chunk_full"}):
            r = streamer.run(mel, Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"], decode=True, collect_frames=True)
            fr = r["enc_frames"]
            for kind in ("full", "block_chunk_full", "sliding"):
                d = np.abs(fr.astype(np.float64) - refs[kind].astype(np.float64))
                pf = d.max(axis=1)
                cos = (fr * refs[kind]).sum() / (np.sqrt((fr ** 2).sum() * (refs[kind] ** 2).sum()) + 1e-30)
                print(f"  STATIC STREAM Q={cfg['Q']:2d} {cfg['mask_mode']:10s} vs one-shot {kind:18s}: "
                      f"max_abs={pf.max():.3f} mean_frame_max={pf.mean():.4f} cos={cos:.4f}", flush=True)
            d = np.abs(fr.astype(np.float64) - refs["block_chunk_full" if cfg["mask_mode"] == "chunk_full" else "sliding"].astype(np.float64))
            pf = d.max(axis=1)
            print("    per-frame max_abs vs same-mask one-shot:", [round(float(x), 2) for x in pf[:min(T, 48)]], flush=True)
            print(f"  STATIC STREAM Q={cfg['Q']:2d} {cfg['mask_mode']:10s}: text={r['text']!r} wer={uwer(u['text'], r['text']):.3f} "
                  f"enc_s={r['enc_s']:.2f} chunks={r['n_chunks']}", flush=True)
    del sess, streamer, tdt
    gc.collect()


if __name__ == "__main__":
    main()
