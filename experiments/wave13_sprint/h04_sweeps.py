import json, numpy as np
from h04_lib import WORK, load_all, build_triggers
data = load_all(); trig = build_triggers(data)
featdoc = json.load(open(WORK / "h04_features.json"))
rows = featdoc["rows"]; F = {r["ordinal"]: r["features"] for r in rows}; D = {r["ordinal"]: r["delta_WtoR"] for r in rows}
pids = data["pids"]; dur = data["dur"]; REFN = sum(len(data["ref_words"][p]) for p in pids)
BASE = {p: None for p in pids}
# baseline per-parent edits from deltas: allW per parent = reported from h04_deltas
deltas_json = json.load(open(WORK / "h04_deltas.json"))
BASE = {p: deltas_json["parents"][p]["edits_allW"]["total"] for p in pids}
BASE_TOT = sum(BASE.values()); dw_base = sum(dur[p] * BASE[p] / len(data["ref_words"][p]) for p in pids) / sum(dur.values())
ACC = {r["ordinal"]: r["accepted"] for r in rows}
FAIL = {o: not a for o, a in ACC.items()}

def ev(rset):
    rset = set(rset)
    per_edits = {p: BASE[p] + sum(D[o] for o in rset if [t for t in trig if t["ordinal"] == o][0]["parent_id"] == p) for p in pids}
    tot = sum(per_edits.values())
    dw = sum(dur[p] * per_edits[p] / len(data["ref_words"][p]) for p in pids) / sum(dur.values())
    return {
        "n_R": len(rset), "n_W": 64 - len(rset),
        "acc_R": sum(1 for o in rset if ACC[o]), "fail_R": sum(1 for o in rset if FAIL[o]),
        "edits": tot, "pooled": tot / REFN, "dw": dw, "per_parent": per_edits,
        "n_parents_worse": sum(1 for p in pids if per_edits[p] > BASE[p]),
        "n_parents_better": sum(1 for p in pids if per_edits[p] < BASE[p]),
        "sum_delta": tot - BASE_TOT,
    }

def show(label, rset):
    e = ev(rset)
    pp = " ".join(f"{p[:4]}:{e['per_parent'][p]-BASE[p]:+d}" for p in pids)
    print(f"{label:44s} R={e['n_R']:2d} W={e['n_W']:2d} accR={e['acc_R']:2d} failR={e['fail_R']:2d} edits={e['edits']:4d} ({e['edits']-BASE_TOT:+3d}) pooled={100*e['pooled']:.3f}% dw={100*e['dw']:.3f}% pWorse={e['n_parents_worse']} [{pp}]")
    return e

print("baseline allW: edits", BASE_TOT, "per", BASE)
ords = [r["ordinal"] for r in rows]

print("\n--- sweep: keep R iff feature >= t (higher better for R) ---")
for feat, ts in [("len_ratio_raw", [0.80,0.85,0.88,0.90,0.92,0.94,0.95,0.96,0.97,0.98,0.99,1.0,1.01,1.02]), ("len_ratio_norm", [0.90,0.93,0.95,0.97,0.98,0.99,1.0,1.01,1.02]), ("R_ends_punct", [0.5])]:
    for t in ts:
        show(f"{feat}>={t}", [o for o in ords if F[o][feat] >= t])

print("\n--- sweep: accept-bit aware: keep R iff accepted & feature >= t ---")
for feat, ts in [("len_ratio_raw", [0.85,0.90,0.92,0.94,0.95,0.96,0.97,0.98,0.99,1.0,1.01]), ("len_ratio_norm", [0.95,0.97,0.98,0.99,1.0,1.01]), ("edit_RW_norm", None), ("edit_RW_raw", None)]:
    if ts is None:
        vals = sorted(set(F[o][feat] for o in ords))
        ts = [v + 0.001 for v in vals[:14]]
    for t in ts:
        if feat.startswith("edit"):
            sel = [o for o in ords if ACC[o] and F[o][feat] <= t]
            show(f"accepted & {feat}<={t:g}", sel)
        else:
            show(f"accepted & {feat}>={t}", [o for o in ords if ACC[o] and F[o][feat] >= t])

print("\n--- sweep: keep R iff len_diff_raw >= d (all triggers) ---")
for d in [-4,-3,-2,-1,0,1,2,3]:
    show(f"len_diff_raw>={d}", [o for o in ords if F[o]["len_diff_raw"] >= d])

print("\n--- combos ---")
show("lenR>=lenW & repeat3_max_R<=1", [o for o in ords if F[o]["len_R"] >= F[o]["len_W"] and F[o]["repeat3_max_R"] <= 1])
show("lenR>=lenW & repeat4_max_R<=1", [o for o in ords if F[o]["len_R"] >= F[o]["len_W"] and F[o]["repeat4_max_R"] <= 1])
show("lenR>=lenW & rescue_count==1", [o for o in ords if F[o]["len_R"] >= F[o]["len_W"] and F[o]["rescue_count"] == 1])
show("lenR>=lenW & (accepted or R_ends_punct)", [o for o in ords if F[o]["len_R"] >= F[o]["len_W"] and (ACC[o] or F[o]["R_ends_punct"] > 0.5)])
show("lenR>=lenW & acc & R_ends_punct", [o for o in ords if F[o]["len_R"] >= F[o]["len_W"] and ACC[o] and F[o]["R_ends_punct"] > 0.5])
show("accepted & lenR>=lenW", [o for o in ords if ACC[o] and F[o]["len_R"] >= F[o]["len_W"]])
show("accepted & lenR>=lenW + failed identical", [o for o in ords if (ACC[o] and F[o]["len_R"] >= F[o]["len_W"]) or (FAIL[o] and F[o]["edit_RW_raw"] == 0)])
show("accepted & lenR>=lenW + failed lenR>=lenW", [o for o in ords if F[o]["len_R"] >= F[o]["len_W"]])
show("accepted & edit_norm<=2 + failed lenR>=lenW", [o for o in ords if (ACC[o] and F[o]["edit_RW_norm"] <= 2) or (FAIL[o] and F[o]["len_R"] >= F[o]["len_W"])])
show("accepted & len_ratio>=0.95 + failed lenR>=lenW", [o for o in ords if (ACC[o] and F[o]["len_ratio_raw"] >= 0.95) or (FAIL[o] and F[o]["len_R"] >= F[o]["len_W"])])
show("accepted & R_ends_punct + failed lenR>=lenW", [o for o in ords if (ACC[o] and F[o]["R_ends_punct"] > 0.5) or (FAIL[o] and F[o]["len_R"] >= F[o]["len_W"])])
show("len_ratio_norm>=0.98", [o for o in ords if F[o]["len_ratio_norm"] >= 0.98])
show("len_ratio_norm>=0.99", [o for o in ords if F[o]["len_ratio_norm"] >= 0.99])
show("len_ratio_norm>=1.0", [o for o in ords if F[o]["len_ratio_norm"] >= 1.0])
show("len_diff_norm>=0", [o for o in ords if F[o]["len_diff_norm"] >= 0])
show("len_diff_norm>=-1", [o for o in ords if F[o]["len_diff_norm"] >= -1])
show("len_diff_norm>=-2", [o for o in ords if F[o]["len_diff_norm"] >= -2])
