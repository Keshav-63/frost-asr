"""Probe data/refs/normalizer stats (no ORT model)."""
import io, json, os, sys, time, wave
from pathlib import Path
import numpy as np

TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
SV = TMP / "stateful_validate"
CS = TMP / "combined_stream"
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
for p in (str(CS), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)
import combined_lib as cl
from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel
from frost.wer import normalize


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


mp = TMP / "monsoon"
refs = {r["id"]: r["text"] for r in json.loads((mp / "refs.json").read_text(encoding="utf-8-sig"))}
wavs6 = sorted(mp.glob("*.wav"))[:6]
print("monsoon ids match:", [(w.stem[:4], w.stem in refs, len(normalize(refs.get(w.stem, '')).split())) for w in wavs6])
print("monsoon refs keys sample:", list(refs)[:3])
for w in wavs6:
    x = read16(w)
    print(" ", w.name, "dur", round(len(x) / 16000, 3), "sr-dur", refs.get(w.stem) is not None)

fb = librosa_fb(128)
tt = time.time()
tv = read16(REPO / "testing_video_english_16k.wav")
raw_tv = sherpa_logmel(tv, fb=fb, normalize="none")
print("TV raw mel", raw_tv.shape, "time", round(time.time() - tt, 2))
print("TV raw per-bin mean range", raw_tv.mean(1).min(), raw_tv.mean(1).max(), "std range", raw_tv.std(1).min(), raw_tv.std(1).max())
# check cl.mel_frontend == norm_pop(raw)
m1 = cl.mel_frontend(tv)
m2 = ((raw_tv - raw_tv.mean(1, keepdims=True)) / (np.sqrt(raw_tv.var(1, keepdims=True)) + 1e-5)).astype(np.float32)
print("mel_frontend == norm_pop(raw):", np.array_equal(m1, m2), float(np.abs(m1 - m2).max()))

# first-chunk std distribution on TV and a couple monsoon wavs
for name, x in [("tv", tv)] + [(w.name[:4], read16(w)) for w in wavs6]:
    raw = sherpa_logmel(x, fb=fb, normalize="none") if name != "tv" else raw_tv
    T = raw.shape[1]
    b0 = raw[:, :128]
    std0 = b0.std(1)
    print(f"  {name}: T_mel={T} binmean=[{raw.mean(1).min():.2f},{raw.mean(1).max():.2f}] "
          f"whole std=[{raw.std(1).min():.3f},{raw.std(1).max():.3f}] first128 std min={std0.min():.4f} p10={np.percentile(std0,10):.3f}")

# load libri 120+60 via combined_lib (timing + audio_s check vs committed bench)
t0 = time.time()
data = cl.load_libri_mels(clean_n=120, other_n=60, verbose=True)
print("libri 180 load+mels s:", round(time.time() - t0, 1))
for s in ("test-clean", "test-other"):
    rows = data[s]
    print(s, "n", len(rows), "audio_s", round(sum(r["dur_s"] for r in rows), 1),
          "idx first/last", rows[0]["idx"], rows[-1]["idx"],
          "frames", sum((r["mel"].shape[1] + 7) // 8 for r in rows))
# save idx lists for later guards
json.dump({s: [r["idx"] for r in data[s]] for s in data}, open(SV / "libri180_indices.json", "w"))
# also 60+30 subset indices
d90 = cl.load_libri_mels(clean_n=60, other_n=30, verbose=False)
print("90 audio_s:", {s: round(sum(r["dur_s"] for r in d90[s]), 1) for s in d90},
      "idx:", {s: [r["idx"] for r in d90[s]][:3] for s in d90})
print("overlap 60vs120 clean idx:", len(set(r["idx"] for r in d90["test-clean"]) & set(r["idx"] for r in data["test-clean"])))
