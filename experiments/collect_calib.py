"""Run the stats probe on calibration audio; accumulate per-DQL-input min/max across files.
Temp only. Usage: python collect_calib.py [tv|monsoon|libri|all]
"""
import io
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode")
D = TMP / "dql_static"
sys.path.insert(0, str(ROOT))
from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel  # noqa: E402

FB = librosa_fb(128)


def read16(path):
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def mel_norm(x):
    raw = sherpa_logmel(x, fb=FB, normalize="none")
    mean = raw.mean(axis=1, keepdims=True)
    var = raw.var(axis=1, keepdims=True)
    return ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)


def load_libri(n_clean=6, n_other=6):
    import soundfile as sf
    import pyarrow.parquet as pq
    rows = []
    for fname, n in (("test.clean.parquet", n_clean), ("test.other.parquet", n_other)):
        t = pq.read_table(TMP / "librispeech" / fname)
        audios = t.column("audio").to_pylist()
        stride = max(1, len(audios) // n)
        c = 0
        for i in range(0, len(audios), stride):
            if c >= n:
                break
            raw = audios[i]
            b = raw["bytes"] if isinstance(raw, dict) else raw
            x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x[:, 0]
            rows.append((f"libri_{fname}_{i}", np.asarray(x, dtype=np.float32)))
            c += 1
    return rows


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "tv"
    out_json = D / f"calib_{which}.json"
    files = []
    if which in ("tv", "all"):
        files.append(("tv", read16(ROOT / "testing_video_english_16k.wav")))
    if which in ("monsoon", "all"):
        mrefs = json.loads((TMP / "monsoon" / "refs.json").read_text(encoding="utf-8-sig"))
        for w in sorted((TMP / "monsoon").glob("*.wav"))[:6]:
            files.append((w.stem, read16(w)))
    if which in ("libri", "all"):
        files.extend(load_libri())

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    t0 = time.time()
    sess = ort.InferenceSession(str(D / "probe_stats.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    onames = [o.name for o in sess.get_outputs()]
    ins = [i.name for i in sess.get_inputs()]
    print("loaded", ins, "outs", len(onames), "in", round(time.time() - t0, 1), "s", flush=True)
    off = onames.index("dqlprobe/0/min")
    assert onames[off::2] == [f"dqlprobe/{i}/min" for i in range(223)]
    assert onames[off + 1::2] == [f"dqlprobe/{i}/max" for i in range(223)]
    n = 223
    gmin = np.full(n, np.inf, dtype=np.float64)
    gmax = np.full(n, -np.inf, dtype=np.float64)
    per_file = []
    for fi, (fname, x) in enumerate(files):
        mel = mel_norm(x)
        t1 = time.time()
        outs = sess.run(None, {ins[0]: np.ascontiguousarray(mel[None]), ins[1]: np.array([mel.shape[1]], dtype=np.int64)})
        vals = np.array([float(np.asarray(o).reshape(-1)[0]) for o in outs[off:]], dtype=np.float64)
        for o in outs[off:]:
            assert np.asarray(o).size == 1, (np.asarray(o).shape,)
        mins, maxs = vals[0::2], vals[1::2]
        assert np.all(mins <= maxs), "min>max?"
        valid = np.isfinite(mins) & np.isfinite(maxs)
        gmin[valid] = np.minimum(gmin[valid], mins[valid])
        gmax[valid] = np.maximum(gmax[valid], maxs[valid])
        per_file.append({"file": fname, "sec": round(len(x) / 16000.0, 2), "mel_T": int(mel.shape[1]),
                         "run_s": round(time.time() - t1, 2)})
        print(f"[{fi+1}/{len(files)}] {fname[:40]:40} sec={len(x)/16000:.1f} T={mel.shape[1]} run={time.time()-t1:.1f}s", flush=True)
        del outs, vals
    dql_info = json.loads((D / "dql_nodes.json").read_text())
    params = []
    n_zero = 0
    for i, info in enumerate(dql_info):
        mn, mx = float(gmin[i]), float(gmax[i])
        if not (np.isfinite(mn) and np.isfinite(mx)):
            mn, mx = 0.0, 1.0
        # DQL semantics: min = min(0, min(x)); max = max(0, max(x))
        dmin, dmax = min(0.0, mn), max(0.0, mx)
        rng = np.float32(dmax) - np.float32(dmin)
        if rng <= 0:
            scale = np.float32(1.0); zp = 0; n_zero += 1
        else:
            scale = np.float32(rng / np.float32(255.0))
            zp = int(np.clip(np.round(-np.float32(dmin) / scale), 0, 255))
        params.append({**info, "raw_min": mn, "raw_max": mx, "dmin": dmin, "dmax": dmax,
                       "scale": float(scale), "zp": int(zp)})
    out = {"which": which, "files": per_file, "n_dql": len(params), "n_zero_range": n_zero,
           "elapsed_s": round(time.time() - t0, 1), "params": params}
    out_json.write_text(json.dumps(out, indent=1))
    print("wrote", out_json, "elapsed", round(time.time() - t0, 1), "s; zero-range", n_zero, flush=True)
    # quick summary: clipping headroom vs TV-only etc. not here
    lo = min(p["raw_min"] for p in params); hi = max(p["raw_max"] for p in params)
    print("global activation range over all nodes:", lo, hi)


if __name__ == "__main__":
    main()
