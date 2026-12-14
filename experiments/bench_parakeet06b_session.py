import json, sys, time, wave
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from pathlib import Path
import numpy as np
from frost import FrostASR
from frost.wer import corpus_wer, corpus_cer

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
M = ROOT / "models-native/parakeet06b-v2"
vad = str(ROOT / "models-native/silero_vad_v5.onnx")

def read16(path):
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x

base = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon")
refs = {r["id"]: r["text"] for r in json.loads((base / "refs.json").read_text(encoding="utf-8-sig"))}
wavs = sorted(base.glob("*.wav"))[:20]
audios = [(w.stem, read16(w)) for w in wavs]

for name, kw in [("off", dict(intra_commit=False)),
                 ("gated10_la3", dict(intra_commit=True, intra_min_seg_s=10.0, intra_agree=3)),
                 ("gated6_la3", dict(intra_commit=True, intra_min_seg_s=6.0, intra_agree=3))]:
    eng = FrostASR.from_en_vad_transducer(
        str(M / "encoder.int8.onnx"), str(M / "decoder.int8.onnx"), str(M / "joiner.int8.onnx"),
        str(M / "tokens.txt"), vad, threads=4, **kw)
    hyps, rlist, lags = [], [], []
    t0 = time.time()
    for stem, x in audios:
        s = eng.create_session()
        fed = 0
        for i in range(0, len(x), 5120):
            piece = x[i:i+5120]
            fed += len(piece)
            for ev in s.push_audio(piece, 16000):
                if ev.stability == "committed":
                    lags.append(fed / 16000.0 - ev.end_time_s)
        hyps.append(s.finalize().committed_text)
        rlist.append(refs.get(stem, ""))
    wall = time.time() - t0
    ls = sorted(lags)
    lag = {"n": len(ls), "p50": round(ls[len(ls)//2], 2) if ls else None}
    print(f"{name}: WER={corpus_wer(rlist, hyps):.4f} CER={corpus_cer(rlist, hyps):.4f} wall={wall:.1f}s commits={lag}", flush=True)
    del eng
print("done")
