import sys, os, re, json, time
from pathlib import Path
from collections import defaultdict, Counter
W = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave13_work")
sys.path.insert(0, str(W))
from scoring_fast import load_e22, load_libri, FastOfficialScorer
from libri_control import get_libri_control, eval_libri_transform, _ctx
import rare_eval
from rare_eval import apply_rare_to_parent, CONFIGS

# add ticker majority-upper variant
CONFIGS2 = dict(CONFIGS)
CONFIGS2["ticker_comp_len3_k25_maj_uppermaj"] = dict(mode="component", edit=1, min_len=3, k=25, k_canon=25, min_canon=2, upper_only="majority")

# patch group_tokens upper_only handling for majority via local copy? simpler edit rare_eval.group_tokens to accept upper_only=="majority"
# We'll do a tiny monkeypatch by copying function? Instead modify rare_eval file in next step; here assume updated.

if __name__ == "__main__":
    rows, offline, rescue, parents = load_e22()
    sc = FastOfficialScorer(rows, parents)
    by = defaultdict(list)
    for r in rows: by[r["parent_id"]].append({"chunk_index": r["chunk_index"], "text": r.get("text") or ""})
    for pid in by: by[pid].sort(key=lambda x: x["chunk_index"])
    lib = get_libri_control()
    results = {}
    for name, cfg in CONFIGS2.items():
        t0 = time.time()
        chunk_texts = {}; all_fires = []; all_groups = []
        for pid in sorted(by):
            new_texts, fires, groups = apply_rare_to_parent(by[pid], cfg)
            if fires:
                for ci, t in new_texts.items():
                    orig = next(x["text"] for x in by[pid] if x["chunk_index"] == ci)
                    if t != orig: chunk_texts[(pid, ci)] = t
                for f in fires: f["parent_id"] = pid
                all_fires.extend(fires); all_groups.extend([dict(g, parent_id=pid) for g in groups])
        jm = sc.join_from_chunks(chunk_texts)
        res = sc.score_texts(jm, label=name)
        # libri fires + control delta
        def tr(row, old, cfg=cfg):
            nt, fs, gs = apply_rare_to_parent([{"chunk_index": 0, "text": old}], cfg)
            return nt[0]
        libres = eval_libri_transform(lib, tr)
        o = res["oasr_official"]; l = res["legacy_whisper_naive"]; fr = res["frost_wer"]
        base_o = sc.baseline["baseline"]["oasr_official"]; base_l = sc.baseline["baseline"]["legacy_whisper_naive"]
        print(f"\n=== {name} cfg={cfg} fires={len(all_fires)} chunks={len(chunk_texts)} ({round(time.time()-t0,1)}s)", flush=True)
        print(f" OASR pooled {100*o['pooled_wer']:.4f} delta {100*(o['pooled_wer']-base_o['pooled_wer']):+.4f} pp | dw {100*o['duration_weighted_wer']:.4f} delta {100*(o['duration_weighted_wer']-base_o['duration_weighted_wer']):+.4f} pp | edits {o['total_edits']} (delta {o['total_edits']-base_o['total_edits']:+d})", flush=True)
        print(f" legacy pooled {100*l['pooled_wer']:.4f} delta {100*(l['pooled_wer']-base_l['pooled_wer']):+.4f} | edits {l['edits']} (delta {l['edits']-base_l['edits']:+d}) | frost edits {fr['edits']} (delta {fr['edits']-sc.baseline['baseline']['frost_wer']['edits']:+d})", flush=True)
        print(" per-parent OASR deltas:", {p["parent_id"]: p["oasr_edits"]-bp["oasr_edits"] for p, bp in zip(res["per_parent"], sc.baseline["baseline"]["per_parent"]) if p["oasr_edits"]!=bp["oasr_edits"]}, flush=True)
        print(f" LIBRI fires={libres['fires']} legacy_edits_delta={libres['legacy_edits_delta']:+d}", flush=True)
        for f in libres["fire_details"][:8]:
            print("   LIBRI:", f["id"], "delta", f["delta_edits"], f["ctx"]["old"][-90:], "=>", f["ctx"]["new"][-90:], flush=True)
        results[name] = {"config": cfg, "fires": all_fires, "groups": all_groups, "chunks_changed": len(chunk_texts),
                         "result": res, "libri": libres}
    (W/"rare_scored_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\nsaved rare_scored_results.json")
