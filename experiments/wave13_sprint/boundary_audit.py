import sys, re, json
from pathlib import Path
W = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave13_work")
sys.path.insert(0, str(W))
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from scoring_fast import load_e22, FastOfficialScorer

rows, offline, rescue, parents = load_e22()
sc = FastOfficialScorer(rows, parents)
by = {}
for r in rows:
    by.setdefault(r["parent_id"], []).append(r)
for pid in by:
    by[pid].sort(key=lambda x: x["chunk_index"])

WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
NUMWORDS = {"zero","one","two","three","four","five","six","seven","eight","nine","ten",
            "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen",
            "twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"}

def toks(t):
    return [w.lower() for w in WORD.findall(t or "")]

def apply_dup(texts, min_n):
    out = list(texts)
    fires = []
    for i in range(len(out) - 1):
        ta, tb = toks(out[i]), toks(out[i + 1])
        best = 0
        for n in (4, 3, 2, 1):
            if n >= min_n and len(ta) >= n and len(tb) >= n and ta[-n:] == tb[:n]:
                best = n
                break
        if best:
            # remove the duplicated prefix words (keep raw suffix of next chunk after those words)
            txt = out[i + 1]
            matches = list(WORD.finditer(txt))
            if len(matches) >= best:
                cut = matches[best - 1].end()
                new = txt[cut:].lstrip(" ,.;:")
                new = new[:1].upper() + new[1:] if new else new
                fires.append({"from_chunk": i, "to_chunk": i + 1, "n": best, "removed": txt[:cut]})
                out[i + 1] = new
    return out, fires

def apply_points(texts):
    out = list(texts)
    fires = []
    for i in range(len(out) - 1):
        prev, nxt = out[i], out[i + 1]
        m = re.search(r"\bpoints?\.(\s*)$", prev)
        first = toks(nxt)[:1]
        if m and first and first[0] in NUMWORDS:
            out[i] = prev[:m.start()] + "point" + m.group(1)
            fires.append({"from_chunk": i, "to_chunk": i + 1, "prev_tail": prev[-30:], "next_head": nxt[:30]})
    return out, fires

def score_cfg(name, fn):
    ct = {}
    allfires = []
    for pid, rs in by.items():
        texts = [(r.get("text") or "") for r in rs]
        out, fires = fn(texts)
        for f in fires:
            f["parent_id"] = pid
        allfires += fires
        for r, t in zip(rs, out):
            ct[(pid, r["chunk_index"])] = t
    res = sc.score_texts(sc.join_from_chunks(ct), label=name)
    base = sc.baseline["baseline"]["per_parent"]
    print(f"\n{name}: fires={len(allfires)} OASR pooled {100*res['oasr_official']['pooled_wer']:.4f} dw {100*res['oasr_official']['duration_weighted_wer']:.4f} edits {res['oasr_official']['total_edits']} legacy {res['legacy_whisper_naive']['edits']}")
    for p, bp in zip(res["per_parent"], base):
        if p["oasr_edits"] != bp["oasr_edits"]:
            print("  ", p["parent_id"], bp["oasr_edits"], "->", p["oasr_edits"])
    for f in allfires[:25]:
        print("  FIRE", f)
    return {"fires": allfires, "result": res}

out = {}
out["dup_n2"] = score_cfg("boundary_dup_n2", lambda t: apply_dup(t, 2))
out["dup_n3"] = score_cfg("boundary_dup_n3", lambda t: apply_dup(t, 3))
out["points_split"] = score_cfg("boundary_points_split", apply_points)
def both(texts):
    a, f1 = apply_points(texts)
    b, f2 = apply_dup(a, 3)
    return b, f1 + f2
out["points_plus_dup3"] = score_cfg("boundary_points_plus_dup3", both)
(W / "boundary_audit_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nwrote boundary_audit_results.json")
