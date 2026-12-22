import json, numpy as np
from h04_lib import WORK, load_all, build_triggers
data = load_all(); trig = build_triggers(data)
featdoc = json.load(open(WORK / "h04_features.json"))
rows = featdoc["rows"]; FEATS = featdoc["feature_names"]
pids = data["pids"]
ds = np.array([r["delta_WtoR"] for r in rows], float)
par = np.array([r["parent_id"] for r in rows])
by_ord = {t["ordinal"]: t for t in trig}

def auc(scores, labels):
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

y_neg = (ds < 0).astype(int)
y_nonpos = (ds <= 0).astype(int)
mask_strict = ds != 0
print("n", len(ds), "neg", y_neg.sum(), "nonpos", y_nonpos.sum(), "strict", mask_strict.sum())

# feature screening with per-parent sign stability
out = []
for name in FEATS:
    x = np.array([r["features"][name] for r in rows], float)
    if np.std(x) < 1e-12: continue
    r_d = float(np.corrcoef(x, ds)[0, 1])
    a_neg = auc(x, y_neg)
    a_nonpos = auc(x, y_nonpos)
    a_strict = auc(x[mask_strict], (ds[mask_strict] < 0).astype(int))
    # per-parent Spearman-ish/point-biserial sign: use correlation with y_neg and with delta
    pr = []
    for pid in pids:
        m = par == pid
        if len(set(ds[m])) > 1:
            pr.append(float(np.corrcoef(x[m], ds[m])[0, 1]))
        else:
            pr.append(0.0)
    pr = np.array(pr)
    sign_stable = int(((pr > 0) == (r_d > 0)).sum())
    out.append((name, r_d, a_neg, a_nonpos, a_strict, sign_stable, pr))
out.sort(key=lambda z: -max(z[2], 1 - z[2]))
print("\nTop by |AUC-0.5| on y_neg (delta<0):")
print(f"{'feature':26s} {'r_delta':>7s} {'AUCneg':>6s} {'AUCnpos':>7s} {'AUCstr':>6s} {'signStab':>8s}  per-parent r signs")
for name, r_d, a_neg, a_nonpos, a_strict, stab, pr in out[:40]:
    signs = "".join("+" if v > 0 else "-" for v in pr)
    print(f"{name:26s} {r_d:+7.3f} {a_neg:6.3f} {a_nonpos:7.3f} {a_strict:6.3f} {stab:>5d}/6   {signs}")

print("\nCross-tab key binary features vs delta sign:")
for name in ["accepted", "R_ends_punct", "R_ends_dangling", "last_tok_eq", "escalated"]:
    x = np.array([r["features"][name] for r in rows], float) > 0.5
    print(f"{name}: n1={x.sum()}")
    for v in [True, False]:
        m = x == v
        if m.sum() == 0: continue
        print(f"   ={v}: n={m.sum():2d} mean_delta={ds[m].mean():+.2f} median={np.median(ds[m]):+.1f} neg={int((ds[m]<0).sum())} zero={int((ds[m]==0).sum())} pos={int((ds[m]>0).sum())} sum_delta={ds[m].sum():+.0f}")

print("\nCross-tab len_R >= len_W (text_only_len_ge_W) vs accepted and delta:")
xlen = np.array([r["features"]["len_R"] >= r["features"]["len_W"] for r in rows])
xacc = np.array([r["features"]["accepted"] > 0.5 for r in rows])
for a in [True, False]:
    for l in [True, False]:
        m = (xacc == a) & (xlen == l)
        print(f"acc={int(a)} lenR>=lenW={int(l)}: n={m.sum():2d} sum_delta={ds[m].sum():+.0f} neg={int((ds[m]<0).sum())} zero={int((ds[m]==0).sum())} pos={int((ds[m]>0).sum())} mean={ds[m].mean() if m.sum() else 0:+.2f}")
print("\nR_ends_punct x accepted:")
xp = np.array([r["features"]["R_ends_punct"] > 0.5 for r in rows])
for a in [True, False]:
    for p in [True, False]:
        m = (xacc == a) & (xp == p)
        print(f"acc={int(a)} R_ends_punct={int(p)}: n={m.sum():2d} sum_delta={ds[m].sum():+.0f} neg={int((ds[m]<0).sum())} zero={int((ds[m]==0).sum())} pos={int((ds[m]>0).sum())}")
print("\nRows with R_ends_punct=1:")
for r in rows:
    t = by_ord[r["ordinal"]]
    if r["features"]["R_ends_punct"] > 0.5:
        print(f"  ord={r['ordinal']} {r['parent_id']} acc={int(r['accepted'])} delta={r['delta_WtoR']:+d} Rtail={t['R'][-60:]!r}")
