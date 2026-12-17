import json
import os
import numpy as np
import psutil

D = r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\dql_static"
os.chdir(D)
for f in ("probe_stats.onnx",):
    try:
        os.remove(f)
        print("removed", f)
    except Exception as e:
        print("not removed", f, e)
print("disk free MB", round(psutil.disk_usage("C:/").free / 2**20))
z = np.load("perfile_stats.npz")
names = [str(s) for s in z["names"]]
mins, maxs = z["mins"], z["maxs"]
dql = json.load(open("dql_nodes.json"))
n = len(dql)
tvmin, tvmax = mins[0], maxs[0]
print("=== nodes where some file range > 2x TV range ===")
for i in range(n):
    rng = maxs[:, i] - mins[:, i]
    tvr = tvmax[i] - tvmin[i]
    ratio = rng / max(tvr, 1e-12)
    big = [(names[j], round(float(ratio[j]), 1), round(float(maxs[j, i]), 3)) for j in range(len(names)) if ratio[j] > 2.0]
    if big:
        print(f"{i:3d} {dql[i]['name'][:68]:68} tv[{tvmin[i]:.3f},{tvmax[i]:.3f}]")
        print("      ", big)
print("=== files exceeding TV max (by >max(5%, 10% TV range)): top 12 nodes ===")
exc = (maxs > tvmax * 1.05 + 1e-6) & ((maxs - tvmax) > 0.1 * (tvmax - tvmin))
cnt = exc.sum(axis=0)
for i in np.argsort(cnt)[::-1][:12]:
    who = [names[j] for j in range(len(names)) if exc[j, i]]
    print(f"{i:3d} {dql[i]['name'][:64]:64} exceed={cnt[i]:2d}/19 max={maxs[:, i].max():.3f} tvmax={tvmax[i]:.3f} files={who[:4]}")
print("=== per-file total exceed count (node,file pairs) ===")
for j in range(len(names)):
    print(f"{names[j][:40]:40} exc_nodes={int(exc[j].sum()):3d} max_over_tv_ratio={float((maxs[j]/np.maximum(tvmax,1e-9)).max()):.2f}")
