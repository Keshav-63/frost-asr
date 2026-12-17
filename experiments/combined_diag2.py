"""Diagnostic 2: isolate attention-pattern effect vs conv-cache/DQL effect.

Single-shot whole-sequence runs of the combined graph with:
  (a) all-False mask (full attention baseline)
  (b) block-causal chunk-full mask (Q=16, L=32): query in chunk c sees keys [chunk_start-L, chunk_end)
  (c) causal sliding mask L=32: keys [q-L, q]
  (d) causal R0: keys [0, q]
and compare transcripts/frames with the streaming runs (Q=16,L=32 chunk_full / sliding).
"""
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
    elif kind == "causal_R0":
        allow = k <= q
    else:
        raise ValueError(kind)
    return (~allow)[None, None, :, :].astype(np.bool_)


def one_shot(sess, names, mel, mask):
    T = mask.shape[2]
    feeds = {"audio_signal": np.ascontiguousarray(mel[None]), "length": np.array([mel.shape[1]], dtype=np.int64),
             "sub_start": np.array([0], dtype=np.int64), "attn_mask": mask,
             "cache_len": np.array(0, dtype=np.int64)}
    for k in range(cl.NL):
        feeds[f"conv_state_{k}"] = np.zeros((1, 1024, 4), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    outs = sess.run(None, feeds)
    d = dict(zip(names, outs))
    return d["outputs"][0].T.copy()  # (T,1024)


def main():
    utts = load_rows("test.clean.parquet", [0, 61, 93]) + load_rows("test.other.parquet", [0])
    b = cl.build_bytes(static_calib=None, verbose=False)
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
        for kind in ("full", "block_chunk_full", "sliding", "causal_R0"):
            m = oneshot_mask(T, kind, Q=16, L=32)
            fr = one_shot(sess, names, mel, m)
            txt = cl.batch_tdt(tdt, fr)[0]
            refs[kind] = fr
            print(f"  ONE-SHOT {kind:18s}: text={txt!r} wer={uwer(u['text'], txt):.3f} (TDT batch)", flush=True)
        for mk in ("chunk_full", "sliding"):
            r = streamer.run(mel, Q=16, L=32, mask_mode=mk, decode=True, collect_frames=True)
            fr = r["enc_frames"]
            for kind in ("full", "block_chunk_full", "sliding"):
                d = np.abs(fr.astype(np.float64) - refs[kind].astype(np.float64))
                cos = (fr * refs[kind]).sum() / (np.sqrt((fr ** 2).sum() * (refs[kind] ** 2).sum()) + 1e-30)
                print(f"  STREAM {mk:10s} vs one-shot {kind:18s}: max_abs={d.max():.3f} mean_frame_max={d.max(axis=1).mean():.3f} cos={cos:.4f}", flush=True)
            print(f"  STREAM {mk:10s}: text={r['text']!r} wer={uwer(u['text'], r['text']):.3f}", flush=True)
    del sess, streamer, tdt
    gc.collect()


if __name__ == "__main__":
    main()
