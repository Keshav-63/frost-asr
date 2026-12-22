"""Extract reference-free runtime features for the 64 Earnings22 trigger rows."""
import json, re, math, statistics, difflib
from collections import Counter
from h04_lib import WORK, load_all, build_triggers, data_utils

data = load_all()
trig = build_triggers(data)
deltas = json.load(open(WORK / "h04_deltas.json"))["triggers"]

NUMBER_WORDS = {"zero","one","two","three","four","five","six","seven","eight","nine","ten","eleven","twelve",
                "thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen","twenty","thirty",
                "forty","fifty","sixty","seventy","eighty","ninety","hundred","thousand","million","billion",
                "trillion","percent","point","first","second","third"}
DANGLING = {"and","the","of","to","in","for","with","a","an","that","on","at","by","from","or","but","as","is","are","was","were","we","our","this","these","those","its","their"}

def lev(a, b):
    # simple DP Levenshtein (word sequences, small)
    n, m = len(a), len(b)
    if n == 0: return m
    if m == 0: return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[m]

def repeat_stats(tokens, n):
    if len(tokens) < n:
        return 0.0, 0, 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    cnt = Counter(grams)
    rep_positions = sum(c - 1 for c in cnt.values() if c > 1)  # extra occurrences
    rep_tokens = sum((c - 1) * n for c in cnt.values() if c > 1)
    return rep_positions / max(1, len(grams)), max(cnt.values()), rep_tokens / max(1, len(tokens))

def max_consecutive_repeat(tokens):
    best = 0; run = 1
    for a, b in zip(tokens, tokens[1:]):
        if a == b:
            run += 1; best = max(best, run)
        else:
            run = 1
    return best

def feats_for(t):
    R_raw = t["R"] or ""; W_raw = t["W"] or ""
    rt = R_raw.split(); wt = W_raw.split()
    rn = data_utils.normalizer(R_raw).split(); wn = data_utils.normalizer(W_raw).split()
    f = {}
    f["accepted"] = 1.0 if t["accepted"] else 0.0
    f["rescue_count"] = float(t["rescue_count"])
    f["escalated"] = 1.0 if t["rescue_count"] >= 2 else 0.0
    f["dur_s"] = float(t["dur_s"])
    f["n_tokens_stream"] = float(t["n_tokens_stream"])
    f["n_tokens_offline"] = float(t["n_tokens_offline"])
    f["rate_ratio_tok"] = float(t["n_tokens_stream"]) / max(1.0, float(t["n_tokens_offline"]))
    f["rate_stream"] = float(t["n_tokens_stream"]) / max(0.1, float(t["dur_s"]))
    f["rate_offline"] = float(t["n_tokens_offline"]) / max(0.1, float(t["dur_s"]))
    # chunk_ms stats
    cms = t["raw"].get("chunk_ms") or []
    cms = [float(x) for x in cms if x is not None]
    f["n_chunks"] = float(len(cms))
    if cms:
        med = statistics.median(cms)
        f["chunk_ms_median"] = med
        f["chunk_ms_mean"] = sum(cms) / len(cms)
        f["chunk_ms_last"] = cms[-1]
        f["chunk_ms_last_ratio"] = cms[-1] / max(1.0, med)
        f["chunk_ms_min"] = min(cms)
        f["chunk_ms_max"] = max(cms)
        f["chunk_ms_cv"] = statistics.pstdev(cms) / max(1e-6, sum(cms) / len(cms))
        f["chunk_ms_n_fast"] = float(sum(1 for x in cms if x < 0.33 * med))
        f["chunk_ms_n_slow"] = float(sum(1 for x in cms if x > 2.0 * med))
    else:
        for k in ["chunk_ms_median","chunk_ms_mean","chunk_ms_last","chunk_ms_last_ratio","chunk_ms_min","chunk_ms_max","chunk_ms_cv","chunk_ms_n_fast","chunk_ms_n_slow"]:
            f[k] = 0.0
    # rewind events
    evs = t["rescue_events"] or []
    if isinstance(evs, str):
        try: evs = json.loads(evs)
        except Exception: evs = []
    last = evs[-1] if evs else {}
    first = evs[0] if evs else {}
    f["n_events"] = float(len(evs))
    f["last_n_tokens_at_rewind"] = float(last.get("n_tokens_at_rewind", 0) or 0)
    f["last_n_chunks_at_rewind"] = float(last.get("n_chunks_at_rewind", 0) or 0)
    f["last_alert_chunk"] = float(last.get("alert_chunk", 0) or 0)
    f["rewind_depth_chunks"] = float((last.get("alert_chunk", 0) or 0) - (last.get("rewind_to", 0) or 0))
    f["first_rewind_to"] = float(first.get("rewind_to", 0) or 0)
    f["rewind_frac"] = float(last.get("rewind_to", 0) or 0) / max(1.0, float(t["chunk_index"] + 1))
    f["rewind_tok_frac"] = f["last_n_tokens_at_rewind"] / max(1.0, f["n_tokens_stream"])
    # text lengths & edits
    lenR, lenW, lenRn, lenWn = len(rt), len(wt), len(rn), len(wn)
    f["len_R"] = float(lenR); f["len_W"] = float(lenW); f["len_Rn"] = float(lenRn); f["len_Wn"] = float(lenWn)
    f["len_ratio_raw"] = lenR / max(1.0, lenW)
    f["len_ratio_norm"] = lenRn / max(1.0, lenWn)
    f["len_diff_raw"] = float(lenR - lenW)
    f["len_diff_norm"] = float(lenRn - lenWn)
    er = lev(rt, wt); en = lev(rn, wn)
    f["edit_RW_raw"] = float(er); f["edit_RW_norm"] = float(en)
    f["sim_RW_raw"] = 1.0 - er / max(1.0, max(lenR, lenW))
    f["sim_RW_norm"] = 1.0 - en / max(1.0, max(lenRn, lenWn))
    sm = difflib.SequenceMatcher(None, rt, wt); f["seqratio_RW_raw"] = sm.ratio()
    smn = difflib.SequenceMatcher(None, rn, wn); f["seqratio_RW_norm"] = smn.ratio()
    # common prefix/suffix
    cp = 0
    for a, b in zip(rt, wt):
        if a.lower() == b.lower(): cp += 1
        else: break
    cs = 0
    for a, b in zip(reversed(rt), reversed(wt)):
        if a.lower() == b.lower(): cs += 1
        else: break
    f["prefix_frac_R"] = cp / max(1.0, lenR)
    f["suffix_frac_R"] = cs / max(1.0, lenR)
    f["prefix_frac_W"] = cp / max(1.0, lenW)
    f["suffix_frac_W"] = cs / max(1.0, lenW)
    # word content set differences
    sR = set(w.lower() for w in rt); sW = set(w.lower() for w in wt)
    f["jaccard_RW"] = len(sR & sW) / max(1, len(sR | sW))
    f["extra_vocab_R"] = len(sR - sW) / max(1.0, len(sR))
    f["missing_vocab_R"] = len(sW - sR) / max(1.0, len(sW))
    # digits / numbers / punctuation
    def digit_count(toks): return sum(1 for w in toks if any(ch.isdigit() for ch in w))
    def number_word_count(toks): return sum(1 for w in toks if w.lower().strip(".,") in NUMBER_WORDS)
    def punct_count(toks): return sum(1 for w in toks if any(ch in w for ch in ".,;:!?-"))
    f["digits_R"] = float(digit_count(rt)); f["digits_W"] = float(digit_count(wt))
    f["digit_delta"] = f["digits_R"] - f["digits_W"]
    f["digit_mismatch_frac"] = abs(f["digits_R"] - f["digits_W"]) / max(1.0, f["digits_R"] + f["digits_W"])
    f["numwords_R"] = float(number_word_count(rt)); f["numwords_W"] = float(number_word_count(wt))
    f["num_delta"] = f["numwords_R"] - f["numwords_W"]
    f["punct_R"] = float(punct_count(rt)); f["punct_W"] = float(punct_count(wt))
    f["punct_rate_R"] = f["punct_R"] / max(1.0, lenR); f["punct_rate_W"] = f["punct_W"] / max(1.0, lenW)
    f["punct_delta"] = f["punct_R"] - f["punct_W"]
    # style-vs-content edit share: raw edits minus norm edits? (normalization-equivalent raw diffs)
    f["edits_removed_by_norm"] = float(max(0, er - en) if False else 0.0)
    # repeats
    for n in (2, 3, 4):
        rr, mxr, tokr = repeat_stats([w.lower() for w in rt], n)
        rw, mxw, tokw = repeat_stats([w.lower() for w in wt], n)
        f[f"repeat{n}_rate_R"] = rr; f[f"repeat{n}_max_R"] = float(mxr); f[f"repeat{n}_tokfrac_R"] = tokr
        f[f"repeat{n}_rate_W"] = rw; f[f"repeat{n}_max_W"] = float(mxw)
    f["repeat2_max_R"] = f.get("repeat2_max_R", 0.0)
    f["max_consec_repeat_R"] = float(max_consecutive_repeat([w.lower() for w in rt]))
    # trailing properties
    def ends_punct(toks): return 1.0 if toks and toks[-1][-1] in ".!?" else 0.0
    f["R_ends_punct"] = ends_punct(rt); f["W_ends_punct"] = ends_punct(wt)
    f["R_ends_dangling"] = 1.0 if rt and rt[-1].lower().strip(".,!?") in DANGLING else 0.0
    f["last_tok_eq"] = 1.0 if rt and wt and rt[-1].lower() == wt[-1].lower() else 0.0
    f["last3_overlap"] = len(set(w.lower() for w in rt[-3:]) & set(w.lower() for w in wt[-3:])) / max(1.0, min(3, len(rt)))
    # digits in R not expanded? normalizer expansion count ratio
    f["norm_len_gain_R"] = lenRn / max(1.0, lenR)
    f["norm_len_gain_W"] = lenWn / max(1.0, lenW)
    f["norm_gain_delta"] = f["norm_len_gain_R"] - f["norm_len_gain_W"]
    # R is strict suffix/prefix truncation of W?
    f["R_prefix_of_W"] = 1.0 if len(rt) < len(wt) and [w.lower() for w in wt[:len(rt)]] == [w.lower() for w in rt] else 0.0
    f["len_shortfall_frac"] = max(0.0, (lenW - lenR) / max(1.0, lenW))
    f["len_excess_frac"] = max(0.0, (lenR - lenW) / max(1.0, lenW))
    return f

FEATS = []
rows = []
for t in trig:
    f = feats_for(t)
    d = deltas[str(t["ordinal"])]
    rows.append({"ordinal": t["ordinal"], "parent_id": t["parent_id"], "chunk_index": t["chunk_index"],
                 "accepted": t["accepted"], "rescue_count": t["rescue_count"],
                 "delta_WtoR": d["delta_WtoR_single"], "delta_current": d["delta_current_W_minus_R"],
                 "features": f})
    FEATS = list(f.keys())

(WORK / "h04_features.json").write_text(json.dumps({"rows": rows, "feature_names": FEATS}, indent=1), encoding="utf-8")
print("n rows", len(rows), "n features", len(FEATS))

if __name__ == "__main__":
    import numpy as np
    ds = np.array([r["delta_WtoR"] for r in rows], dtype=float)
    y = (ds < 0).astype(float)
    print("label R-better (delta<0):", int(y.sum()), "delta==0:", int((ds == 0).sum()), "delta>0:", int((ds > 0).sum()))
    # point-biserial correlation between feature and binary label and delta regression
    print("\nTop feature correlations (Pearson r with delta_WtoR; negative = higher feature -> R better):")
    res = []
    for name in FEATS:
        x = np.array([r["features"][name] for r in rows], dtype=float)
        if np.std(x) < 1e-12:
            continue
        r_d = float(np.corrcoef(x, ds)[0, 1])
        # AUC vs label delta<0 (rank-based, ties 0.5)
        pos = x[y == 1]; neg = x[y == 0]
        auc = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
        # also label delta<0 vs delta>0 excluding ties
        m = ds != 0; x2 = x[m]; y2 = (ds[m] < 0).astype(float)
        pos2 = x2[y2 == 1]; neg2 = x2[y2 == 0]
        auc_strict = float(((pos2[:, None] > neg2[None, :]).sum() + 0.5 * (pos2[:, None] == neg2[None, :]).sum()) / (len(pos2) * len(neg2)))
        res.append((name, r_d, auc, auc_strict, float(np.mean(x[y == 1])), float(np.mean(x[y == 0]))))
    res.sort(key=lambda z: -abs(z[1]))
    for name, r_d, auc, auc_s, m1, m0 in res[:45]:
        print(f"{name:24s} r_delta={r_d:+.3f} AUC(d<0)={auc:.3f} AUC(strict)={auc_s:.3f} mean_Rbetter={m1:.3f} mean_other={m0:.3f}")
