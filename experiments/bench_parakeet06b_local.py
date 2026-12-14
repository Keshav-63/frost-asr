import json, sys, time, wave
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from pathlib import Path
import numpy as np
import sherpa_onnx
from frost.wer import corpus_wer, corpus_cer

M = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    tokens=str(M / "tokens.txt"), encoder=str(M / "encoder.int8.onnx"),
    decoder=str(M / "decoder.int8.onnx"), joiner=str(M / "joiner.int8.onnx"),
    num_threads=4, decoding_method="greedy_search", provider="cpu",
    sample_rate=16000, feature_dim=128, model_type="nemo_transducer")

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

def decode(path):
    x = read16(path)
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    return s.result.text.strip(), len(x) / 16000.0

base = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon")
refs = {r["id"]: r["text"] for r in json.loads((base / "refs.json").read_text(encoding="utf-8-sig"))}
wavs = sorted(base.glob("*.wav"))[:20]
hyps, rlist = [], []
t0 = time.time()
for wav in wavs:
    hyp, dur = decode(wav)
    hyps.append(hyp)
    rlist.append(refs.get(wav.stem, ""))
    print(wav.name[:12], "hyp:", hyp[:70], flush=True)
wall = time.time() - t0
print(f"MONSOON20 0.6B-v2 offline: WER={corpus_wer(rlist, hyps):.4f} CER={corpus_cer(rlist, hyps):.4f} wall={wall:.1f}s")

for name, p in [("testing_video", r"C:\Users\Keshav suthar\Desktop\frost-asr\testing_video_english_16k.wav"),
                ("mic_laptop", r"C:\Users\Keshav suthar\Desktop\frost-asr\mic_laptop.wav")]:
    hyp, dur = decode(p)
    print(f"\n{name} ({dur:.1f}s):\n{hyp}\n")
    Path(rf"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\p06b_{name}.txt").write_text(hyp, encoding="utf-8")
