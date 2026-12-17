"""Per-file DQL-input min/max over calibration audio + save TV layer0 x_norm.
Requires probe_stats.onnx from build_stats_probe.py. Temp only.
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode")
D = TMP / "dql_static"
sys.path.insert(0, str(D))
from collect_calib import FB, mel_norm, read16, load_libri  # noqa: E402

L0X = "/layers.0/norm_self_att/LayerNormalization_output_0"


def main():
    files = [("tv", read16(ROOT / "testing_video_english_16k.wav"))]
    for w in sorted((TMP / "monsoon").glob("*.wav"))[:6]:
        files.append((w.stem, read16(w)))
    files.extend(load_libri())
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    sess = ort.InferenceSession(str(D / "probe_stats.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    onames = [o.name for o in sess.get_outputs()]
    ins = [i.name for i in sess.get_inputs()]
    off = onames.index("dqlprobe/0/min")
    assert onames[-1] == L0X
    assert all(onames[off + 2 * i].startswith(f"dqlprobe/{i}/") for i in range(223))
    mins_all, maxs_all, names = [], [], []
    t0 = time.time()
    for fi, (fname, x) in enumerate(files):
        mel = mel_norm(x)
        outs = sess.run(None, {ins[0]: np.ascontiguousarray(mel[None]),
                               ins[1]: np.array([mel.shape[1]], dtype=np.int64)})
        vals = np.array([float(np.asarray(o).reshape(-1)[0]) for o in outs[off:off + 446]], dtype=np.float64)
        mins_all.append(vals[0::2]); maxs_all.append(vals[1::2]); names.append(fname)
        if fname == "tv":
            xnorm = np.asarray(outs[-1], dtype=np.float32)
            np.save(D / "tv_l0_xnorm.npy", xnorm)
            print("saved tv x_norm", xnorm.shape, "range", float(xnorm.min()), float(xnorm.max()), flush=True)
        print(f"[{fi+1}/{len(files)}] {fname[:40]:40} T={mel.shape[1]}", flush=True)
        del outs, vals
    np.savez(D / "perfile_stats.npz", names=np.array(names), mins=np.array(mins_all), maxs=np.array(maxs_all))
    print("saved perfile_stats.npz elapsed", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
