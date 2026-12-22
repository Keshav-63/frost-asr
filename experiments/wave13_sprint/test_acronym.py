import sys, os, json, time, copy
from pathlib import Path
W = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave13_work")
sys.path.insert(0, str(W))
from scoring_fast import *
from frost.view.itn import finance_acronym_view

rows, offline, rescue, parents = load_e22()
sc = FastOfficialScorer(rows, parents)
t0=time.time()
chunk_texts = {}
fires = []
for r in rows:
    pid, ci = r["parent_id"], r["chunk_index"]
    t = r.get("text") or ""
    t2 = finance_acronym_view(t)
    if t2 != t:
        fires.append({"parent_id": pid, "chunk_index": ci, "old": t, "new": t2})
        chunk_texts[(pid, ci)] = t2
jm = sc.join_from_chunks(chunk_texts)
res = sc.score_texts(jm, label="acronym_base")
print("fast score time", round(time.time()-t0,1), "fires", len(fires), "changed", res["changed_parents"])
print(json.dumps(res["oasr_official"], indent=1))
print(json.dumps(res["legacy_whisper_naive"], indent=1))
print(json.dumps(res["frost_wer"], indent=1))
base = sc.baseline["baseline"]
for p, bp in zip(res["per_parent"], base["per_parent"]):
    print(p["parent_id"], "OASR", p["oasr_edits"], "vs", bp["oasr_edits"], "delta", p["oasr_edits"]-bp["oasr_edits"], "| leg", p["legacy_whisper_edits"], "vs", bp["legacy_whisper_edits"], "delta", p["legacy_whisper_edits"]-bp["legacy_whisper_edits"], "| frost", p["frost_edits"], "delta", p["frost_edits"]-bp["frost_edits"])
# write transformed rows for full score_run verification
out_rows = []
for r in rows:
    r2 = dict(r)
    key = (r["parent_id"], r["chunk_index"])
    if key in chunk_texts: r2["text"] = chunk_texts[key]
    out_rows.append(r2)
with open(W/"acronym_transformed_rows.jsonl", "w", encoding="utf-8") as f:
    for r in out_rows: f.write(json.dumps(r, ensure_ascii=False)+"\n")
# Libri fires
lib = load_libri()
lf = 0
for r in lib:
    if finance_acronym_view(r.get("text") or "") != (r.get("text") or ""):
        lf += 1
        print("LIBRI FIRE", r.get("id"), r.get("text")[:120])
print("libri rows", len(lib), "fires", lf)
# offline/rescue fires
for name, data in [("offline", offline), ("rescue", rescue)]:
    fs = [r for r in data if finance_acronym_view(r.get("text") or "") != (r.get("text") or "")]
    print(name, "fires", len(fs), [(r["parent_id"], r["chunk_index"]) for r in fs])
# example fire contexts
for f in fires:
    print("FIRE", f["parent_id"], f["chunk_index"])
