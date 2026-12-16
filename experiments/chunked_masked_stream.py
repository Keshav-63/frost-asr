#!/usr/bin/env python3
"""Chunked-window INCREMENTAL encoding test with masked-attention encoder.

For each chunk t: slice audio window [t-LEFT, t+CORE+RIGHT], compute 128-mel
(sherpa_mel, per-window pop norm), run the (masked) encoder, keep CORE
encoder frames, drop left-context and right frames. Stitch all cores and
TDT-greedy decode once at the end (same tokens as a streaming emitter
would see once each core becomes ready).

Reports WER vs refs and encoder wall time, so we can compare:
  whole-file encode vs chunked-window encode (cost) and WER (accuracy).
"""
import argparse, io, json, sys, time, wave
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel
from frost.wer import corpus_wer, corpus_cer, wer, cer

FB = librosa_fb(128)
VOCAB = 1025
BLANK = 1024
MAX_TOK = 5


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


class Encoder:
    def __init__(self, d: Path, threads=2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(str(d / "encoder.int8.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(d / "decoder.int8.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.joi = ort.InferenceSession(str(d / "joiner.int8.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
        self.enc_in, self.enc_len = self.enc.get_inputs()[0].name, self.enc.get_inputs()[1].name
        self.dec_names = [i.name for i in self.dec.get_inputs()]
        self.joi_names = [i.name for i in self.joi.get_inputs()]
        self.tokens = [ln.split()[0] for ln in (d / "tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]

    def run_enc(self, mel_norm):
        outs = self.enc.run(None, {self.enc_in: np.ascontiguousarray(mel_norm[None].astype(np.float32)),
                                   self.enc_len: np.array([mel_norm.shape[1]], dtype=np.int64)})
        return outs[0][0].T.copy()

    def run_dec(self, token, states):
        feeds = {self.dec_names[0]: np.array([[token]], dtype=np.int32),
                 self.dec_names[1]: np.array([1], dtype=np.int32)}
        for nm, st in zip(self.dec_names[2:], states):
            feeds[nm] = st
        outs = self.dec.run(None, feeds)
        return outs[0], [outs[2], outs[3]]

    def tdt(self, enc_TD):
        T = enc_TD.shape[0]
        states = [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]
        dec_out, states = self.run_dec(BLANK, states)
        pieces, njoin = [], 0
        tf, t = 0, 0
        while t < T:
            enc_cur = np.ascontiguousarray(enc_TD[t].reshape(1, 1024, 1))
            logit = self.joi.run(None, {self.joi_names[0]: enc_cur, self.joi_names[1]: dec_out})[0].ravel()
            njoin += 1
            y = int(np.argmax(logit[:VOCAB]))
            skip = int(np.argmax(logit[VOCAB:VOCAB + 5]))
            if y != BLANK:
                pieces.append(self.tokens[y])
                dec_out, states = self.run_dec(y, states)
                tf += 1
            if skip > 0:
                tf = 0
            if tf >= MAX_TOK:
                tf = 0; skip = 1
            if y == BLANK and skip == 0:
                tf = 0; skip = 1
            t += skip
        return "".join(pieces).replace("▁", " ").strip()


def mel_window(seg):
    raw = sherpa_logmel(seg, fb=FB, normalize="none")
    mean = raw.mean(axis=1, keepdims=True)
    var = raw.var(axis=1, keepdims=True)
    return ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)


def chunked_encode(enc: Encoder, x, core_s, left_s, right_s, progress=None):
    """Return stitched enc (T_enc, 1024) and per-chunk encode times."""
    core = int(core_s * 16000); left = int(left_s * 16000); right = int(right_s * 16000)
    # align core with mel frame grid (multiples of 8*160=1280)
    core_m = (core // 1280) * 1280
    T = len(x)
    cores = []
    times = []
    pos = 0
    while pos < T:
        end = min(T, pos + core_m)
        lo = max(0, pos - left)
        hi = min(T, end + right)
        seg = x[lo:hi]
        if len(seg) < 1280:
            seg = np.pad(seg, (0, 1280 - len(seg)))
        mel = mel_window(seg)
        # enc frames: window start lo corresponds to mel frame 0; core starts at mel (pos-lo)/160
        off_m = (pos - lo) // 160
        n_core_m = min(core_m, end - pos) // 160
        enc_out = None
        t0 = time.time()
        # zero right pad to multiple of 8 mel frames handled inside encoder
        enc_out = enc.run_enc(mel)
        dt = time.time() - t0
        f0 = int(np.ceil(off_m / 8))
        f1 = int(np.ceil((off_m + n_core_m) / 8))
        f1 = min(f1, len(enc_out))
        cores.append(enc_out[f0:f1])
        times.append(dt)
        if progress is not None:
            progress(pos, end, dt)
        pos = end
        if end >= T:
            break
    return np.concatenate(cores, axis=0), times


def stream_decode(enc: Encoder, x, core_s, left_s, right_s):
    stitched, times = chunked_encode(enc, x, core_s, left_s, right_s)
    return enc.tdt(stitched), times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--core", type=float, default=2.0)
    ap.add_argument("--left", type=float, default=2.0)
    ap.add_argument("--right", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--libri", action="store_true")
    args = ap.parse_args()
    d = Path(args.model_dir)
    enc = Encoder(d, threads=2)

    out = {}
    if args.libri:
        import pyarrow.parquet as pq
        import soundfile as sf
        DATA = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\librispeech")
        for sname, fname, n in (("test-clean", "test.clean.parquet", 60), ("test-other", "test.other.parquet", 30)):
            t = pq.read_table(DATA / fname)
            audios = t.column("audio").to_pylist(); texts = t.column("text").to_pylist()
            stride = max(1, len(texts) // n)
            hyps, refs, wall, aud = [], [], 0.0, 0.0
            for i in range(0, len(texts), stride):
                if len(hyps) >= n: break
                raw = audios[i]; b = raw["bytes"] if isinstance(raw, dict) else raw
                x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
                if x.ndim > 1: x = x[:, 0]
                text, times = stream_decode(enc, x.astype(np.float32), args.core, args.left, args.right)
                hyps.append(text); refs.append(texts[i]); wall += sum(times); aud += len(x) / 16000.0
            out[sname] = {"wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
                          "enc_rtf": round(wall / aud, 3)}
            print(sname, out[sname], flush=True)
    else:
        tv = read16(ROOT / "testing_video_english_16k.wav")
        tv_ref = json.loads((ROOT / "results/parakeet06b_v2_local.json").read_text(encoding="utf-8"))["testing_video_text"]
        text, times = stream_decode(enc, tv, args.core, args.left, args.right)
        out["tv"] = {"wer": round(wer(tv_ref, text), 4), "cer": round(cer(tv_ref, text), 4),
                     "enc_s": round(sum(times), 2), "enc_rtf": round(sum(times) / (len(tv) / 16000.0), 3),
                     "n_chunks": len(times), "chunk_med_s": round(float(np.median(times)), 3)}
        print("tv", out["tv"], flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
