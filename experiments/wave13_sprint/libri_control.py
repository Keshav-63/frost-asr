import sys, os, re, json
from pathlib import Path
from collections import Counter, defaultdict
W = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave13_work")
sys.path.insert(0, str(W))
from scoring_fast import load_libri, root
from experiments.full_libri_bench import get_whisper_normalizer
from frost.wer import _edit_distance

CACHE = W / "libri_baseline_legacy.json"

def get_libri_control():
    lib = load_libri()
    if CACHE.exists():
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
        if len(cache) == len(lib):
            for r, c in zip(lib, cache):
                r["_base_edits"] = c["edits"]; r["_ref_words"] = c["words"]
            return lib
    wn = get_whisper_normalizer()
    cache = []
    for r in lib:
        rt = wn(r["ref"]).split(); ht = wn(r["text"] or "").split()
        e = _edit_distance(rt, ht)
        r["_base_edits"] = e; r["_ref_words"] = len(rt)
        cache.append({"edits": e, "words": len(rt)})
    CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return lib

def eval_libri_transform(lib, transform_row):
    """transform_row(row) -> new text. Returns counts and legacy Whisper deltas (only changed rows rescored)."""
    wn = get_whisper_normalizer()
    fires = []
    edits_delta = 0
    changed_edits = 0
    for r in lib:
        old = r.get("text") or ""
        new = transform_row(r, old)
        if new != old:
            rt = wn(r["ref"]).split(); ht = wn(new).split()
            e = _edit_distance(rt, ht)
            d = e - r["_base_edits"]
            edits_delta += d
            changed_edits += e
            fires.append({"id": r.get("id"), "split": r.get("split"), "old": old, "new": new, "delta_edits": d,
                          "ctx": _ctx(old, new)})
    return {"n_rows": len(lib), "fires": len(fires), "legacy_edits_delta": edits_delta, "changed_rows_legacy_edits": changed_edits, "fire_details": fires}

def _ctx(old, new):
    i = 0
    while i < min(len(old), len(new)) and old[i] == new[i]:
        i += 1
    j = 0
    while j < min(len(old)-i, len(new)-i) and old[-1-j] == new[-1-j]:
        j += 1
    return {"old": old[max(0, i-40):len(old)-j+40], "new": new[max(0, i-40):len(new)-j+40]}

if __name__ == "__main__":
    lib = get_libri_control()
    tot_e = sum(r["_base_edits"] for r in lib); tot_w = sum(r["_ref_words"] for r in lib)
    print("Libri rows", len(lib), "legacy baseline edits", tot_e, "words", tot_w, "WER", round(100*tot_e/tot_w,4))
