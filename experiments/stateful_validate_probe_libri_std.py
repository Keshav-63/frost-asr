"""Probe Libri 60+30 first-chunk / whole per-bin std and causal-normalizer diagnostics (CPU-light)."""
import sys, time
import numpy as np
sys.path.insert(0, r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\stateful_validate")

# NOTE: deliberately not importing sv_lib heavy stuff beyond loaders; keep this tiny.
import sv_lib as sv

t0 = time.time()
items = sv.load_libri_raw(60, 30)
print("loaded", len(items), "in", round(time.time() - t0, 1), "s")
mins = []
p10s = []
wholes = []
sil = 0
for it in items:
    raw = it["raw"].astype(np.float64)
    b0 = raw[:, :128]
    sd0 = b0.std(1)
    mins.append(sd0.min())
    p10s.append(np.percentile(sd0, 10))
    wholes.append(raw.std(1).min())
    sil += int((sd0 < 0.05).sum())
mins = np.array(mins); p10s = np.array(p10s); wholes = np.array(wholes)
print("first-128-frame per-utt min bin std: min", round(mins.min(), 4), "p10", round(np.percentile(mins, 10), 4), "median", round(np.median(mins), 4))
print("utts with a bin std<0.05 in first block:", int((mins < 0.05).sum()), "total such bins:", sil)
print("whole-utt min bin std: min", round(wholes.min(), 4), "p10", round(np.percentile(wholes, 10), 4), "median", round(np.median(wholes), 4))
# how big are cum/hard normalized abs maxima per mode across a subset (first 15 items)
ctx = sv.get_calib()
for mode in ("whole", "cum", "cum_floor", "cum_prior", "fixed_calib", "fixed_first", "ema"):
    amax = []; p999 = []
    for it in items[:20]:
        m = sv.normalize_mel(it["raw"], mode, ctx)
        amax.append(float(np.abs(m).max())); p999.append(float(np.percentile(np.abs(m), 99.9)))
    print(f"{mode:12s} absmax over 20 utts: max={max(amax):.1f} median={np.median(amax):.1f}  p99.9 median={np.median(p999):.2f}")
