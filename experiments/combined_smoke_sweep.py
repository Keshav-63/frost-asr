"""Smoke test for sweep-round-2 lookahead configs (Q=16 A=12/16/24 hid/vis, Q=8 A=8 vis/hid):
frames line up, incremental == batch TDT, shapes/masks sane. Temp only."""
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
import eval_lookahead as el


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


def main():
    utts = load_rows("test.clean.parquet", [0, 61]) + load_rows("test.other.parquet", [0])
    print("utts:", [(round(u["dur_s"], 2), u["mel"].shape[1], (u["mel"].shape[1] + 7) // 8) for u in utts], flush=True)
    tdt = cl.TDTDecoder(threads=2)
    for core_q, keys in ((16, ("M12", "M16", "M24", "U8", "U16", "U24")), (8, ("Q8U8", "Q8M8"))):
        print(f"\n######## build lookahead_q={core_q} ...", flush=True)
        b = cl.build_bytes(static_calib=None, verbose=False, lookahead_q=core_q)
        sess = cl.make_session(b, threads=2, arena=True)
        del b
        gc.collect()
        streamer = cl.CombinedStreamer(sess, tdt=tdt)
        for k in keys:
            cfg = el.LA_CONFIGS[k]
            for ui, u in enumerate(utts):
                mel = u["mel"]
                T_exp = (mel.shape[1] + 7) // 8
                t0 = time.perf_counter()
                r = streamer.run_lookahead(mel, Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"], decode=True,
                                           collect_frames=True, lookahead=cfg["lookahead"],
                                           hide_lookahead_keys=cfg["hide"])
                dt = time.perf_counter() - t0
                fr = r.pop("enc_frames")
                bt, bj = cl.batch_tdt(tdt, fr)
                ok_frames = (r["frames"] == T_exp == len(fr))
                ok_inc = (r["text"] == bt)
                rows = r["rows"]
                # state/keys sanity: first non-tail chunk E==Q+A; core==Q; T_total==cache_len+E
                full = [x for x in rows if x["T_new"] == cfg["Q"] + cfg["lookahead"]]
                if not ok_frames or not ok_inc:
                    print(f"FAIL {k} utt{ui} frames {r['frames']}/{T_exp}/{len(fr)} inc_eq_batch {ok_inc}", flush=True)
                    print("  inc:", r["text"], "\n  batch:", bt, flush=True)
                if ui == 0:
                    print(f"{k:5s} {cfg['label']:28s} utt0: frames={r['frames']}/{T_exp} inc==batch={ok_inc} "
                          f"chunks={r['n_chunks']} full_chunks={len(full)} enc_s={r['enc_s']:.2f} wall={dt:.2f} "
                          f"chunk(core,E,Ttot)={[(x['core'], x['T_new'], x['T_total']) for x in rows][:4]} "
                          f"masked_frac={[round(x['masked_frac'], 3) for x in rows[:4]]}", flush=True)
            # print utt1/utt2 transcripts briefly
            print(f"      texts: utt1={r['text']!r} utt2(prev) ok", flush=True)
        del sess, streamer
        gc.collect()
    print("\nsmoke done", flush=True)


if __name__ == "__main__":
    main()
