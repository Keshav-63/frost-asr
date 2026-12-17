"""Diagnostic 4: conv right-lookahead variant (build lookahead_q=16): does removing the
depthwise-conv right-edge boundary error restore streaming accuracy vs one-shot block mask?"""
import gc
import io
import os
import sys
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
    if kind == "block_chunk_full":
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
    return dict(zip(names, outs))["outputs"][0].T.copy()


def main():
    static = "--static" in sys.argv
    calib = cl.DQL_TV_CALIB if static else None
    utts = load_rows("test.clean.parquet", [0, 61, 93]) + load_rows("test.other.parquet", [0])
    b = cl.build_bytes(static_calib=calib, verbose=True, lookahead_q=16)
    sess = cl.make_session(b, threads=2, arena=True)
    del b
    gc.collect()
    tdt = cl.TDTDecoder(threads=2)
    streamer = cl.CombinedStreamer(sess, tdt=tdt)
    names = streamer.out_names
    tag = "STATIC" if static else "DYN"
    for ui, u in enumerate(utts):
        mel = u["mel"]
        T = (mel.shape[1] + 7) // 8
        print(f"\n=== utt{ui} dur={u['dur_s']:.2f}s T={T} ref={u['text']!r}", flush=True)
        refs = {}
        for kind in ("block_chunk_full", "sliding"):
            for Qm in (16, 8):
                fr = one_shot(sess, names, mel, oneshot_mask(T, kind, Q=Qm, L=32))
                txt = cl.batch_tdt(tdt, fr)[0]
                refs[(kind, Qm)] = fr
                print(f"  {tag} ONE-SHOT {kind:16s} Q={Qm}: text={txt!r} wer={uwer(u['text'], txt):.3f}", flush=True)
        Q = 16
        for mk in ("chunk_full", "sliding"):
            r = streamer.run_lookahead(mel, Q=Q, L=32, mask_mode=mk, decode=True, collect_frames=True, lookahead=4)
            fr = r["enc_frames"]
            kind = "block_chunk_full" if mk == "chunk_full" else "sliding"
            ref = refs[(kind, Q)]
            d = np.abs(fr.astype(np.float64) - ref.astype(np.float64))
            pf = d.max(axis=1)
            cos = (fr * ref).sum() / (np.sqrt((fr ** 2).sum() * (ref ** 2).sum()) + 1e-30)
            print(f"  {tag} LOOKAHEAD4 Q={Q} {mk:10s}: text={r['text']!r} wer={uwer(u['text'], r['text']):.3f} "
                  f"max_abs={pf.max():.3f} mean_frame_max={pf.mean():.4f} cos={cos:.4f}", flush=True)
            print("    per-frame max_abs vs same-mask one-shot:", [round(float(x), 2) for x in pf[:min(T, 48)]], flush=True)
            print("    core/lookahead per chunk:", [(x["core"], x["T_new"], x["T_new"] - x["core"]) for x in r["rows"]], flush=True)
    del sess, streamer, tdt
    gc.collect()


if __name__ == "__main__":
    main()
