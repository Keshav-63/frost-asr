"""Exact OASR scoring of oracle sets and reference-free hand rules on the 64 triggers."""
import json, time, sys
from h04_lib import WORK, load_all, build_triggers, FastScorer, merged_text, data_utils

data = load_all(); sc = FastScorer(data)
trig = build_triggers(data)
by_parent = data["by_parent"]
deltas = json.load(open(WORK / "h04_deltas.json"))["triggers"]
featdoc = json.load(open(WORK / "h04_features.json"))
F = {r["ordinal"]: r["features"] for r in featdoc["rows"]}
D = {r["ordinal"]: r["delta_WtoR"] for r in featdoc["rows"]}
trig_by_ord = {t["ordinal"]: t for t in trig}

# canonical variants keyed by tuple/list of ordinals using R
def score_rset(rset, label=""):
    rset = set(rset)
    texts = {}
    for pid in data["pids"]:
        def fn(r):
            t = trig_by_ord.get(r["chunk_ordinal"])
            if t is None:
                return r["text"]
            return t["R"] if t["ordinal"] in rset else t["W"]
        texts[pid] = merged_text(by_parent, pid, fn)
    s = sc.score_texts(texts)
    return s

def summarize(label, rset):
    s = score_rset(rset, label)
    rset = set(rset)
    acc = [t for t in trig if t["accepted"]]
    fail = [t for t in trig if not t["accepted"]]
    rec = {
        "label": label, "n_R": len(rset), "n_W": 64 - len(rset),
        "accepted_kept_R": sum(1 for t in acc if t["ordinal"] in rset),
        "accepted_dropped_W": sum(1 for t in acc if t["ordinal"] not in rset),
        "failed_kept_R": sum(1 for t in fail if t["ordinal"] in rset),
        "failed_W": sum(1 for t in fail if t["ordinal"] not in rset),
        "edits": s["edits"], "pooled": s["pooled"], "dw": s["dw"],
        "ins": s["ins"], "del": s["del"], "sub": s["sub"],
        "per_parent": {pid: s["per_parent"][pid]["total"] for pid in data["pids"]},
    }
    return rec

BASELINE_PER = {pid: None for pid in data["pids"]}
baseline_sets = {}
rules = []  # (name, desc, fn(r)->bool)

def add(name, desc, fn):
    rules.append((name, desc, fn))

add("always_W", "rescue=off (W on all 64 triggers)", lambda o, t, f: False)
add("always_R", "R on all 64 triggers (raw streaming rescue)", lambda o, t, f: True)
add("current_rescue", "R iff accepted (44 R / 20 W) = Wave-14 rescue", lambda o, t, f: t["accepted"])
add("oracle_all_neg", "ORACLE (uses labels): R iff delta<0", lambda o, t, f: D[o] < 0)
add("oracle_all_nonpos", "ORACLE (uses labels): R iff delta<=0", lambda o, t, f: D[o] <= 0)
add("oracle_acc_neg", "ORACLE accepted-only: accepted & delta<0", lambda o, t, f: t["accepted"] and D[o] < 0)
add("oracle_acc_nonpos", "ORACLE accepted-only: accepted & delta<=0", lambda o, t, f: t["accepted"] and D[o] <= 0)
add("oracle_acc_all_plus_failed_nonpos", "ORACLE-ish: accepted all + failed delta<=0", lambda o, t, f: t["accepted"] or D[o] <= 0)
add("oracle_rset_nonzero_keep_acc", "ORACLE-ish: accepted all + failed delta<0", lambda o, t, f: t["accepted"] or D[o] < 0)

# ---- hand rules ----
add("accepted_rc1", "accepted & rescue_count==1", lambda o, t, f: t["accepted"] and t["rescue_count"] == 1)
add("no_escalated", "rescue_count==1 (R on accepted rc1 only; W on escalated)", lambda o, t, f: t["rescue_count"] == 1 and t["accepted"])
add("accepted_edit_raw_le5", "accepted & edit_RW_raw<=5", lambda o, t, f: t["accepted"] and f["edit_RW_raw"] <= 5)
add("accepted_edit_raw_le10", "accepted & edit_RW_raw<=10", lambda o, t, f: t["accepted"] and f["edit_RW_raw"] <= 10)
add("accepted_edit_norm_le2", "accepted & edit_RW_norm<=2", lambda o, t, f: t["accepted"] and f["edit_RW_norm"] <= 2)
add("accepted_edit_norm_le4", "accepted & edit_RW_norm<=4", lambda o, t, f: t["accepted"] and f["edit_RW_norm"] <= 4)
add("accepted_edit_norm_le6", "accepted & edit_RW_norm<=6", lambda o, t, f: t["accepted"] and f["edit_RW_norm"] <= 6)
add("accepted_sim_raw_ge_080", "accepted & sim_RW_raw>=0.80", lambda o, t, f: t["accepted"] and f["sim_RW_raw"] >= 0.80)
add("accepted_sim_raw_ge_085", "accepted & sim_RW_raw>=0.85", lambda o, t, f: t["accepted"] and f["sim_RW_raw"] >= 0.85)
add("accepted_repeat4_clean", "accepted & repeat4_max_R<=1", lambda o, t, f: t["accepted"] and f["repeat4_max_R"] <= 1)
add("accepted_len_ge_W", "accepted & len_R>=len_W", lambda o, t, f: t["accepted"] and f["len_R"] >= f["len_W"])
add("accepted_len_ratio_ge_095", "accepted & len_ratio_raw>=0.95", lambda o, t, f: t["accepted"] and f["len_ratio_raw"] >= 0.95)
add("accepted_no_short_no_rep4", "accepted & no shortfall & no repeated 4-gram", lambda o, t, f: t["accepted"] and f["len_shortfall_frac"] <= 0.10 and f["repeat4_max_R"] <= 1)
add("accepted_extra_vocab_le_015", "accepted & extra_vocab_R<=0.15", lambda o, t, f: t["accepted"] and f["extra_vocab_R"] <= 0.15)
add("accepted_digits_zero", "accepted & digits_R==0", lambda o, t, f: t["accepted"] and f["digits_R"] == 0)
add("accepted_R_ends_punct", "accepted & R ends with .!?", lambda o, t, f: t["accepted"] and f["R_ends_punct"] == 1)
add("accepted_rewind_deep", "accepted & rewind_depth_chunks>=3", lambda o, t, f: t["accepted"] and f["rewind_depth_chunks"] >= 3)
# failed rescue recovery rules (reduce fallbacks)
add("acc_plus_identical", "accepted OR R==W (keeps failed identical-text rows)", lambda o, t, f: t["accepted"] or t["R_eq_W"])
add("acc_plus_failed_noshort", "accepted OR (failed & len_shortfall<=0.10)", lambda o, t, f: t["accepted"] or f["len_shortfall_frac"] <= 0.10)
add("acc_plus_failed_noshort_norep4", "accepted OR (failed & no shortfall & no repeat4)", lambda o, t, f: t["accepted"] or (f["len_shortfall_frac"] <= 0.10 and f["repeat4_max_R"] <= 1))
add("acc_plus_failed_noshort_norep4_endpunct", "accepted OR (failed & no shortfall & no repeat4 & R_ends_punct)", lambda o, t, f: t["accepted"] or (f["len_shortfall_frac"] <= 0.10 and f["repeat4_max_R"] <= 1 and f["R_ends_punct"] == 1))
add("acc_plus_failed_sim080", "accepted OR (failed & sim_RW_raw>=0.80)", lambda o, t, f: t["accepted"] or f["sim_RW_raw"] >= 0.80)
add("acc_plus_failed_editraw_le12", "accepted OR (failed & edit_RW_raw<=12)", lambda o, t, f: t["accepted"] or f["edit_RW_raw"] <= 12)
add("acc_plus_failed_editnorm_le9", "accepted OR (failed & edit_RW_norm<=9)", lambda o, t, f: t["accepted"] or f["edit_RW_norm"] <= 9)
# pure text-only (no accepted flag, no labels)
add("text_only_noshort", "text-only: len_shortfall_frac<=0.10", lambda o, t, f: f["len_shortfall_frac"] <= 0.10)
add("text_only_noshort_norep4", "text-only: no shortfall & no repeated 4-gram", lambda o, t, f: f["len_shortfall_frac"] <= 0.10 and f["repeat4_max_R"] <= 1)
add("text_only_sim_ge_080", "text-only: sim_RW_raw>=0.80", lambda o, t, f: f["sim_RW_raw"] >= 0.80)
add("text_only_edit_norm_le6", "text-only: edit_RW_norm<=6", lambda o, t, f: f["edit_RW_norm"] <= 6)
add("text_only_edit_norm_le4", "text-only: edit_RW_norm<=4", lambda o, t, f: f["edit_RW_norm"] <= 4)
add("text_only_len_ge_W", "text-only: len_R>=len_W", lambda o, t, f: f["len_R"] >= f["len_W"])
add("text_only_repeat4_clean", "text-only: repeat4_max_R<=1", lambda o, t, f: f["repeat4_max_R"] <= 1)
add("text_only_rate_ratio_le_25", "text-only: rate_ratio_tok<=2.5", lambda o, t, f: f["rate_ratio_tok"] <= 2.5)
add("text_only_seqratio_ge_080", "text-only: seqratio_RW_raw>=0.80", lambda o, t, f: f["seqratio_RW_raw"] >= 0.80)

t0 = time.time()
out = {"rules": [], "meta": {}}
for name, desc, fn in rules:
    rset = [o for o, t, f in [(t["ordinal"], t, F[t["ordinal"]]) for t in trig] if fn(o, t, f)]
    rec = summarize(name, rset)
    rec["desc"] = desc
    out["rules"].append(rec)
    print(f"[{time.time()-t0:5.1f}s] {name:42s} R={rec['n_R']:2d} W={rec['n_W']:2d} (accR {rec['accepted_kept_R']:2d} fR {rec['failed_kept_R']:2d}) edits={rec['edits']:4d} pooled={100*rec['pooled']:.3f}% dw={100*rec['dw']:.3f}%", flush=True)
(WORK / "h04_rules.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("done", time.time() - t0)
