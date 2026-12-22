"""Leave-one-parent-out (6 folds) evaluation of tiny closed-form R-vs-W selectors."""
import json, numpy as np
from h04_lib import WORK, load_all, build_triggers
data = load_all(); trig = build_triggers(data)
featdoc = json.load(open(WORK / "h04_features.json"))
rows = featdoc["rows"]; F = {r["ordinal"]: r["features"] for r in rows}; D = {r["ordinal"]: r["delta_WtoR"] for r in rows}
deltas_json = json.load(open(WORK / "h04_deltas.json"))
pids = data["pids"]; dur = data["dur"]; REF_LEN = {p: len(data["ref_words"][p]) for p in pids}; REFN = sum(REF_LEN.values())
BASE = {p: deltas_json["parents"][p]["edits_allW"]["total"] for p in pids}; BASE_TOT = sum(BASE.values())
ords = np.array([r["ordinal"] for r in rows])
par = np.array([r["parent_id"] for r in rows])
acc = np.array([r["accepted"] for r in rows], bool)
delta = np.array([D[o] for o in ords], float)
y_neg = (delta < 0).astype(float)
y_nonpos = (delta <= 0).astype(float)
strict = delta != 0


def auc(scores, labels):
    pos = scores[labels == 1]; neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def mat(names):
    return np.column_stack([np.array([F[int(o)][n] for o in ords], float) for n in names])


def fit_ols(Xtr, ytr, lam=0.0):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-9] = 1.0
    Z = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    P = np.eye(Z.shape[1]) * lam; P[0, 0] = 0.0
    w = np.linalg.solve(Z.T @ Z + P, Z.T @ ytr)
    return {"kind": "ols", "mu": mu, "sd": sd, "w": w}

def pred_ols(m, X):
    Z = np.column_stack([np.ones(len(X)), (X - m["mu"]) / m["sd"]])
    return Z @ m["w"]

def fit_logit(Xtr, ytr, lam=1.0, iters=50):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-9] = 1.0
    Z = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    w = np.zeros(Z.shape[1]); w[0] = np.log((ytr.mean() + 1e-6) / (1 - ytr.mean() + 1e-6))
    P = np.eye(Z.shape[1]) * lam; P[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        Wd = np.maximum(p * (1 - p), 1e-9)
        g = Z.T @ (p - ytr) + P @ w
        H = Z.T @ (Z * Wd[:, None]) + P + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-8: break
    return {"kind": "logit", "mu": mu, "sd": sd, "w": w}

def pred_logit(m, X):
    Z = np.column_stack([np.ones(len(X)), (X - mu_std(m, X))]) if False else None
    mu = m["mu"]; sd = m["sd"]
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return 1.0 / (1.0 + np.exp(-np.clip(Z @ m["w"], -30, 30)))


def lopo(names, target, model, lam=0.0, thresh=0.0, tie_keep=False):
    """target: 'delta' | 'neg' | 'nonpos'; model: 'ols' | 'logit'. Returns dict."""
    Xall = mat(names)
    if target == "delta":
        y = delta
    elif target == "neg":
        y = y_neg
    elif target == "nonpos":
        y = y_nonpos
    else:
        raise ValueError(target)
    oof = np.zeros(len(ords)); chosen = np.zeros(len(ords), bool)
    fold_models = {}
    for p in pids:
        te = par == p; tr = ~te
        if model == "ols":
            m = fit_ols(Xall[tr], y[tr], lam=lam)
            s = pred_ols(m, Xall[te])
            # for delta regression s = predicted delta; for binary targets s = prob of R-better
            if target == "delta":
                keep = (s < thresh) | (tie_keep & (s == thresh))
            else:
                keep = (s > thresh) | (tie_keep & (s == thresh))
        else:
            m = fit_logit(Xall[tr], y[tr], lam=lam)
            s = pred_logit(m, Xall[te])
            keep = (s > thresh) | (tie_keep & (s == thresh))
        oof[te] = s; chosen[te] = keep
        fold_models[p] = {"w": [float(x) for x in m["w"]], "mu": [float(x) for x in m["mu"]], "sd": [float(x) for x in m["sd"]]}
    per = {}
    for p in pids:
        m = par == p
        per[p] = int(BASE[p] + sum(delta[i] for i in range(len(ords)) if m[i] and chosen[i]))
    tot = sum(per.values())
    dw = sum(dur[p] * per[p] / REF_LEN[p] for p in pids) / sum(dur.values())
    # AUCs
    keep_score = -oof if target == "delta" else oof
    auc_neg = auc(keep_score, y_neg)
    auc_nonpos = auc(keep_score, y_nonpos)
    auc_strict = auc(keep_score[strict], (delta[strict] < 0).astype(float))
    res = {
        "features": names, "target": target, "model": model, "lam": lam, "thresh": thresh,
        "edits": int(tot), "delta_edits": int(tot - BASE_TOT), "pooled": tot / REFN, "dw": dw,
        "n_R": int(chosen.sum()), "n_W": int((~chosen).sum()),
        "acc_R": int((chosen & acc).sum()), "fail_R": int((chosen & ~acc).sum()),
        "acc_dropped_W": int((~chosen & acc).sum()), "fail_W": int((~chosen & ~acc).sum()),
        "n_parents_worse": int(sum(1 for p in pids if per[p] > BASE[p])),
        "n_parents_better": int(sum(1 for p in pids if per[p] < BASE[p])),
        "per_parent_edits": per, "per_parent_delta": {p: per[p] - BASE[p] for p in pids},
        "auc_neg": auc_neg, "auc_nonpos": auc_nonpos, "auc_strict": auc_strict,
        "fold_models": fold_models,
        "oof_scores": [float(x) for x in oof], "chosen": [bool(x) for x in chosen],
    }
    return res


def full_fit(names, target, model, lam=0.0, thresh=0.0):
    Xall = mat(names)
    y = delta if target == "delta" else (y_neg if target == "neg" else y_nonpos)
    if model == "ols":
        m = fit_ols(Xall, y, lam=lam)
        s = pred_ols(m, Xall)
        keep = (s < thresh) if target == "delta" else (s > thresh)
    else:
        m = fit_logit(Xall, y, lam=lam)
        s = pred_logit(m, Xall)
        keep = s > thresh
    return {"w": [float(x) for x in m["w"]], "mu": [float(x) for x in m["mu"]], "sd": [float(x) for x in m["sd"]],
            "scores": [float(x) for x in s], "chosen": [bool(x) for x in keep]}


if __name__ == "__main__":
    specs = []
    fsets = {
        "L1": ["len_ratio_raw"],
        "L2": ["len_diff_raw"],
        "L3": ["len_ratio_raw", "accepted"],
        "L4": ["len_ratio_raw", "accepted", "R_ends_punct"],
        "L5": ["len_ratio_raw", "accepted", "R_ends_punct", "edit_RW_norm"],
        "L6": ["len_ratio_raw", "accepted", "R_ends_punct", "repeat4_max_R", "rescue_count"],
        "L7": ["len_diff_raw", "accepted", "edit_RW_norm", "rescue_count"],
        "L8": ["len_ratio_raw", "edit_RW_norm", "repeat3_max_R", "rescue_count", "R_ends_punct"],
        "L9": ["len_ratio_raw", "accepted", "R_ends_punct", "edit_RW_norm", "rescue_count"],
        "L10": ["len_diff_raw", "edit_RW_norm"],
        "L11": ["len_ratio_raw", "R_ends_punct"],
        "L12": ["len_diff_raw", "accepted"],
        "L13": ["len_ratio_raw", "accepted", "extra_vocab_R"],
        "L14": ["len_ratio_raw", "accepted", "digits_W", "repeat3_max_R"],
        "L15": ["len_shortfall_frac", "accepted", "repeat4_max_R"],
    }
    out = []
    for fname, names in fsets.items():
        for target in ["delta", "neg", "nonpos"]:
            if target == "delta":
                out.append((fname, lopo(names, "delta", "ols", lam=0.0, thresh=0.0)))
                out.append((fname, lopo(names, "delta", "ols", lam=5.0, thresh=0.0)))
            else:
                out.append((fname, lopo(names, target, "ols", lam=0.0, thresh=0.5)))
                out.append((fname, lopo(names, target, "logit", lam=1.0, thresh=0.5)))
    # print sorted by edits
    out.sort(key=lambda z: z[1]["edits"])
    print(f"{'id':4s} {'target':7s} {'model':5s} {'lam':>4s} | edits dBase R  W accR failR | pooled    dw     | pWorse pBetter | AUCneg AUCnpos AUCstr")
    for fname, r in out:
        print(f"{fname:4s} {r['target']:7s} {r['model']:5s} {r['lam']:4.1f} | {r['edits']:5d} {r['delta_edits']:+4d} {r['n_R']:2d} {r['n_W']:2d} {r['acc_R']:3d} {r['fail_R']:3d}  | {100*r['pooled']:.3f}% {100*r['dw']:.3f}% | {r['n_parents_worse']:2d}     {r['n_parents_better']:2d}     | {r['auc_neg']:.3f}  {r['auc_nonpos']:.3f}  {r['auc_strict']:.3f}")
    res = [dict(r, id=fname) for fname, r in out]
    (WORK / "h04_lopo_all.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
