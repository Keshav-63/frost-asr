"""Exact per-trigger counterfactual OASR edit deltas on the 64 Earnings22 triggers."""
import json, time
from pathlib import Path
from h04_lib import WORK, load_all, build_triggers, FastScorer, merged_text

data = load_all()
sc = FastScorer(data)
by_parent = data["by_parent"]
trig = build_triggers(data)

# map ordinal -> trigger
trig_by_ord = {t["ordinal"]: t for t in trig}
by_par_trig = {}
for t in trig:
    by_par_trig.setdefault(t["parent_id"], []).append(t)

def state_texts(pid, r_set):
    """r_set = set of ordinals in this parent using R; others triggers use W."""
    def fn(r):
        t = trig_by_ord.get(r["chunk_ordinal"])
        if t is None:
            return r["text"]  # non-trigger streaming text (identical across variants)
        return t["R"] if t["ordinal"] in r_set else t["W"]
    return merged_text(by_parent, pid, fn)

def pedits(pid, r_set):
    return sc.parent_edits(pid, state_texts(pid, r_set))

t0 = time.time()
out = {"parents": {}, "triggers": {}}
totals = {k: 0 for k in ["allW", "allR", "current"]}
for pid in data["pids"]:
    ts = by_par_trig.get(pid, [])
    ords = [t["ordinal"] for t in ts]
    all_set = frozenset(ords)
    cur_set = frozenset(t["ordinal"] for t in ts if t["accepted"])
    cW = pedits(pid, frozenset())
    cR = pedits(pid, all_set)
    cC = pedits(pid, cur_set)
    totals["allW"] += cW["total"]; totals["allR"] += cR["total"]; totals["current"] += cC["total"]
    print(f"[{time.time()-t0:6.1f}s] {pid}: n={len(ts)} allW={cW['total']} current={cC['total']} allR={cR['total']}", flush=True)
    out["parents"][pid] = {"n_triggers": len(ts), "edits_allW": cW, "edits_allR": cR, "edits_current": cC}
    for k in ords:
        t = trig_by_ord[k]
        sW = frozenset([k])
        sR_wo = all_set - {k}
        c_WtoR = pedits(pid, sW)
        c_RtoW = pedits(pid, sR_wo)
        rec = {
            "delta_WtoR_single": c_WtoR["total"] - cW["total"],   # >0 means R worse than W (all others W)
            "delta_RtoW_single": c_RtoW["total"] - cR["total"],   # >0 means switching k to W hurts (all others R)
            "edits_WtoR_single": c_WtoR["total"],
            "edits_RtoW_single": c_RtoW["total"],
        }
        # current-state counterfactual: effect on parent edits of choosing W vs R for k, others at current rescue state
        if k in cur_set:
            c_alt = pedits(pid, cur_set - {k})
            rec["delta_current_W_minus_R"] = c_alt["total"] - cC["total"]  # >0: W worse (keep R); <0: W better (fallback accepted)
        else:
            c_alt = pedits(pid, cur_set | {k})
            rec["delta_current_W_minus_R"] = cC["total"] - c_alt["total"]  # >0: W worse than R (i.e. R better); <0: R worse (W better)
        rec["edits_current_alt"] = c_alt["total"]
        out["triggers"][str(k)] = rec
    print(f"[{time.time()-t0:6.1f}s]   done single flips; example deltas WtoR={[out['triggers'][str(k)]['delta_WtoR_single'] for k in ords]}", flush=True)

out["totals"] = totals
out["elapsed_s"] = time.time() - t0
(WORK / "h04_deltas.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("totals edits:", totals, "elapsed", round(time.time() - t0, 1))
print("delta_WtoR == -delta_RtoW count:", sum(out["triggers"][str(t["ordinal"])]["delta_WtoR_single"] == -out["triggers"][str(t["ordinal"])]["delta_RtoW_single"] for t in trig), "/", len(trig))
