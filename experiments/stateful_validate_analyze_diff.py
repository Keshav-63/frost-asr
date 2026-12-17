import json, sys
from pathlib import Path
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from frost.wer import _edit_distance, normalize, wer, cer
SV = Path(__file__).resolve().parent
d = json.load(open(SV / "task2_causal_norm.json", encoding="utf-8"))

def wdiff(a, b):
    ra, rb = normalize(a).split(), normalize(b).split()
    # simple token diff via dp backtrack-ish: just report counts + tokens unique diff
    sa, sb = set(ra), set(rb)
    return f"refwords {len(ra)} hypwords {len(rb)} edits {_edit_distance(ra, rb)}"

for key in ("U24", "U16"):
    ck = d["configs"][key]
    lib = ck.get("libri", {})
    if "whole" in lib and "cum" in lib:
        print("==", key, "libri per-utt WER changes cum vs whole")
        for s in ("test-clean", "test-other"):
            w = {u["idx"]: u for u in lib["whole"]["sets"][s]["utts"]}
            c = {u["idx"]: u for u in lib["cum"]["sets"][s]["utts"]}
            diffs = []
            for idx in w:
                ew = _edit_distance(normalize(w[idx]["ref"]).split(), normalize(w[idx]["hyp"]).split())
                ec = _edit_distance(normalize(c[idx]["ref"]).split(), normalize(c[idx]["hyp"]).split())
                if ew != ec or w[idx]["hyp"] != c[idx]["hyp"]:
                    diffs.append((idx, ew, ec, w[idx]["hyp"] != c[idx]["hyp"]))
            print(" ", s, "utts with changed hyp:", sum(1 for x in diffs if x[3]), "WER edit changes (idx, whole_edits, cum_edits):", [(x[0], x[1], x[2]) for x in diffs if x[1] != x[2]])
    tv = ck.get("tvmonsoon", {})
    for mode in ("cum", "cum_prior", "fixed_first", "ema", "fixed_calib"):
        if mode in tv and "whole" in tv:
            h0 = tv["whole"]["sets"]["tv"]["utts"][0]["hyp"]
            h1 = tv[mode]["sets"]["tv"]["utts"][0]["hyp"]
            e0 = _edit_distance(normalize(tv["whole"]["sets"]["tv"]["utts"][0]["ref"]).split(), normalize(h0).split())
            e1 = _edit_distance(normalize(tv[mode]["sets"]["tv"]["utts"][0]["ref"]).split(), normalize(h1).split())
            print(f"  {key} TV whole edits {e0} -> {mode} edits {e1}; hyp same={h0==h1}")
            if mode in ("cum", "cum_prior") and h0 != h1:
                r = normalize(tv["whole"]["sets"]["tv"]["utts"][0]["ref"]).split()
                import difflib
                sm = difflib.SequenceMatcher(None, normalize(h0).split(), normalize(h1).split())
                ch = [(tag, " ".join(normalize(h0).split()[i1:i2]), " ".join(normalize(h1).split()[j1:j2])) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
                print("   diff whole->mode:", ch)
