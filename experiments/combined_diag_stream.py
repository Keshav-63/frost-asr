"""Diagnostic: streaming configs vs whole-file single-shot on a few Libri utts (temp only)."""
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
from frost.wer import wer as uwer, cer as ucer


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


def run_whole(sess, names, mel):
    T = (mel.shape[1] + 7) // 8
    feeds = {"audio_signal": np.ascontiguousarray(mel[None]), "length": np.array([mel.shape[1]], dtype=np.int64),
             "sub_start": np.array([0], dtype=np.int64),
             "attn_mask": np.zeros((1, 1, T, T), dtype=np.bool_), "cache_len": np.array(0, dtype=np.int64)}
    for k in range(cl.NL):
        feeds[f"conv_state_{k}"] = np.zeros((1, 1024, 4), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    outs = sess.run(None, feeds)
    d = dict(zip(names, outs))
    return d["outputs"][0].T.copy()  # (T,1024)


def main():
    utts = []
    for parquet, idxs in (("test.clean.parquet", [0, 61, 93]), ("test.other.parquet", [0])):
        utts.extend(load_rows(parquet, idxs))
    print("utts:", [(u["dur_s"], u["mel"].shape[1], (u["mel"].shape[1] + 7) // 8) for u in utts], flush=True)

    b = cl.build_bytes(static_calib=None, verbose=True)
    sess = cl.make_session(b, threads=2, arena=True)
    del b
    gc.collect()
    tdt = cl.TDTDecoder(threads=2)
    streamer = cl.CombinedStreamer(sess, tdt=tdt)
    out_names = streamer.out_names

    for ui, u in enumerate(utts):
        mel = u["mel"]
        T = (mel.shape[1] + 7) // 8
        whole = run_whole(sess, out_names, mel)
        res_whole = streamer.run(mel, Q=max(64, T + 1), L=32, mask_mode="chunk_full", decode=True, collect_frames=True)
        print(f"\n=== utt{ui} dur={u['dur_s']:.2f}s T={T} ref={u['text']!r}", flush=True)
        print(f"  single-chunk text (==whole): {res_whole['text']!r} wer={uwer(u['text'], res_whole['text']):.3f}", flush=True)
        for cfg in ({"Q": 16, "L": 32, "mask_mode": "chunk_full"}, {"Q": 16, "L": 32, "mask_mode": "sliding"},
                    {"Q": 8, "L": 32, "mask_mode": "chunk_full"}, {"Q": 8, "L": 32, "mask_mode": "sliding"},
                    {"Q": 16, "L": 32, "mask_mode": "chunk_full", "fn": 16}):
            if "fn" in cfg:
                continue
            r = streamer.run(mel, Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"], decode=True, collect_frames=True)
            fr = r["enc_frames"]
            d = np.abs(fr.astype(np.float64) - whole.astype(np.float64))
            pf = d.max(axis=1)
            cos = (fr * whole).sum() / (np.sqrt((fr ** 2).sum() * (whole ** 2).sum()) + 1e-30)
            print(f"  Q={cfg['Q']} L={cfg['L']} {cfg['mask_mode']}: text={r['text']!r} wer={uwer(u['text'], r['text']):.3f} "
                  f"frames={r['frames']} chunks={r['n_chunks']} enc_s={r['enc_s']:.2f} max_abs={pf.max():.2f} "
                  f"mean_frame_max={pf.mean():.3f} cos={cos:.4f}", flush=True)
            print("    per-frame max_abs:", [round(float(x), 1) for x in pf[:min(T, 48)]], flush=True)
            if ui == 0:
                print("    chunk masked_frac:", [round(x["masked_frac"], 3) for x in r["rows"]], flush=True)
    del sess, streamer, tdt
    gc.collect()


if __name__ == "__main__":
    main()
