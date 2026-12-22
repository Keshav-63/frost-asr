import json, sys, numpy as np
from h04_lopo import (data, trig, F, D, pids, dur, REF_LEN, REFN, BASE, BASE_TOT, ords, par, acc, delta,
                      y_neg, y_nonpos, strict, auc, mat, lopo, full_fit)
from h04_lib import WORK

def detail(fname, names, target, model, lam, thresh, tie_keep=False):
    r = lopo(names, target, model, lam=lam, thresh=thresh, tie_keep=tie_keep)
    ff = full_fit(names, target, model, lam=lam, thresh=thresh)
    print("=" * 120)
    print(f"{fname} features={names} target={target} model={model} lam={lam} thresh={thresh}")
    print(f"LOPO edits={r['edits']} (base {BASE_TOT}, {r['delta_edits']:+d}) pooled={100*r['pooled']:.3f}% dw={100*r['dw']:.3f}% R={r['n_R']} W={r['n_W']} accR={r['acc_R']} failR={r['fail_R']} accDropW={r['acc_dropped_W']} failW={r['fail_W']}")
    print(f"AUCneg={r['auc_neg']:.3f} AUCnonpos={r['auc_nonpos']:.3f} AUCstrict={r['auc_strict']:.3f}")
    print("per-parent: " + " ".join(f"{p}:{r['per_parent_edits'][p]}({r['per_parent_delta'][p]:+d})" for p in pids))
    print("fold coefficients (w0, w1..):")
    for p in pids:
        w = r["fold_models"][p]["w"]
        print(f"  heldout {p}: " + " ".join(f"{x:+.3f}" for x in w))
    print("full-fit coefficients:", " ".join(f"{x:+.3f}" for x in ff["w"]), " mu=", [round(x,3) for x in ff["mu"]], " sd=", [round(x,3) for x in ff["sd"]])
    # per fold decisions on held-out triggers
    oof = np.array(r["oof_scores"]); chosen = np.array(r["chosen"])
    for p in pids:
        m = par == p
        idx = np.where(m)[0]
        keep = [int(ords[i]) for i in idx if chosen[i]]
        drop = [int(ords[i]) for i in idx if not chosen[i]]
        print(f"  {p}: base={BASE[p]} lopo={r['per_parent_edits'][p]} R={keep} W={drop}")
    return r, ff

if __name__ == "__main__":
    specs = json.load(open(WORK / "h04_lopo_all.json"))
    calls = [
        ("L2", ["len_diff_raw"], "delta", "ols", 0.0, 0.0),
        ("L12", ["len_diff_raw", "accepted"], "delta", "ols", 0.0, 0.0),
        ("L7", ["len_diff_raw", "accepted", "edit_RW_norm", "rescue_count"], "delta", "ols", 0.0, 0.0),
        ("L4", ["len_ratio_raw", "accepted", "R_ends_punct"], "delta", "ols", 0.0, 0.0),
        ("L8", ["len_ratio_raw", "edit_RW_norm", "repeat3_max_R", "rescue_count", "R_ends_punct"], "nonpos", "ols", 0.0, 0.5),
        ("L8", ["len_ratio_raw", "edit_RW_norm", "repeat3_max_R", "rescue_count", "R_ends_punct"], "nonpos", "logit", 1.0, 0.5),
    ]
    for c in calls:
        detail(*c)
