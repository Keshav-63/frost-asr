import sys, os, gzip, json, re, time
from pathlib import Path
from collections import defaultdict
root = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
W = TMP / "wave13_work"
for p in (str(root), str(root / "experiments" / "whisper_normalizer"), str(root / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)
from normalizer import eval_utils as eu
from experiments.score_earnings22_official import score_run, _load_jsonl
from experiments.full_libri_bench import get_whisper_normalizer
from frost.wer import _edit_distance, normalize as frost_norm

def load_jsonl(p):
    return _load_jsonl(Path(p))

def gz_rows(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def load_e22():
    rows = gz_rows(root / "results/regression/earnings22_aa_v1/chunks.jsonl.gz")
    offline = gz_rows(TMP / "earnings22_aa_offline_ckpt.jsonl")
    rescue = gz_rows(TMP / "earnings22_aa_rescue_v1_ckpt/chunks.jsonl")
    parents = {r["id"]: r for r in load_jsonl(TMP / "earnings22_aa_chunked/earnings22_cleaned_aa_v1.jsonl")}
    return rows, offline, rescue, parents

def load_libri():
    out = []
    for split in ("test-clean", "test-other"):
        out.extend(gz_rows(root / f"results/regression/libri_full_bench_v2/{split}.jsonl.gz"))
    return out

class FastOfficialScorer:
    """Exact official OASR component scores, caching unchanged parent counts from baseline score_run JSON."""
    def __init__(self, rows, parents, baseline_json="official_baseline_scores.json"):
        self.rows = rows
        self.parents = parents
        self.wn = get_whisper_normalizer()
        self.baseline = json.loads((W / baseline_json).read_text(encoding="utf-8"))
        self.by = defaultdict(list)
        for r in rows:
            self.by[r["parent_id"]].append(r)
        for pid in self.by:
            self.by[pid].sort(key=lambda r: r["chunk_index"])
        self.durations = {pid: sum(float(r.get("dur_s", r.get("duration")) or 0.0) for r in rs) for pid, rs in self.by.items()}
        # cache baseline per-parent counts from official score_run JSON
        self.base_pp = {p["parent_id"]: p for p in self.baseline["baseline"]["per_parent"]}
        # baseline concatenated text per parent for equality check
        self.base_joined = {}
        for pid, rs in self.by.items():
            pred = " ".join((r.get("text") or "").strip() for r in rs if (r.get("text") or "").strip())
            self.base_joined[pid] = pred
        self.nscore_calls = 0

    def score_texts(self, join_map, label="cfg", base_cache=None, full_align=False):
        """join_map: pid -> joined pred text (already space-joined chunks). Returns metrics dict.
        For unchanged parent text reuse baseline counts (official score_run per_parent)."""
        pp = []
        tot = dict(ins=0, del_=0, sub=0, total=0, ref_len=0)
        dw_num = 0.0
        leg_edits = leg_words = 0; leg_dw_num = 0.0
        f_edits = f_words = 0; f_dw_num = 0.0
        changed_parents = []
        for pid in sorted(self.by):
            pred = join_map[pid]
            dur = self.durations[pid]
            ref = self.parents[pid]["transcript"]
            if pred == self.base_joined[pid]:
                bp = self.base_pp[pid]
                c = {"ins": bp["oasr_ins"], "del": bp["oasr_del"], "sub": bp["oasr_sub"], "total": bp["oasr_edits"], "ref_len": bp["oasr_ref_len"], "err_rate": bp["oasr_wer"]}
                le, lw = bp["legacy_whisper_edits"], bp["legacy_whisper_ref_len"]
                fe, fw = bp["frost_edits"], bp["frost_ref_len"]
            else:
                changed_parents.append(pid)
                c = eu._align_pair((ref, pred, "en", False)); self.nscore_calls += 1
                rt = self.wn(ref).split(); ht = self.wn(pred).split()
                le = _edit_distance(rt, ht); lw = len(rt)
                fr = frost_norm(ref).split(); fh = frost_norm(pred).split()
                fe = _edit_distance(fr, fh); fw = len(fr)
            tot["ins"] += c["ins"]; tot["del_"] += c["del"]; tot["sub"] += c["sub"]; tot["total"] += c["total"]; tot["ref_len"] += c["ref_len"]
            wer_p = float(c["err_rate"])
            dw_num += dur * wer_p
            leg_edits += le; leg_words += lw; leg_dw_num += dur * (le / lw if lw else 0.0)
            f_edits += fe; f_words += fw; f_dw_num += dur * (fe / fw if fw else 0.0)
            pp.append({
                "parent_id": pid, "duration_s": round(dur, 2),
                "oasr_ins": c["ins"], "oasr_del": c["del"], "oasr_sub": c["sub"], "oasr_edits": c["total"],
                "oasr_ref_len": c["ref_len"], "oasr_wer": wer_p,
                "legacy_whisper_edits": le, "legacy_whisper_ref_len": lw,
                "legacy_whisper_wer": (le / lw if lw else None),
                "frost_edits": fe, "frost_ref_len": fw, "frost_wer": (fe / fw if fw else None),
                "changed": pid in changed_parents,
            })
        dur_sum = sum(self.durations.values())
        return {
            "label": label, "n_parents": len(pp), "n_chunks": len(self.rows), "audio_s": dur_sum,
            "oasr_official": {
                "pooled_wer": tot["total"] / tot["ref_len"] if tot["ref_len"] else None,
                "total_edits": tot["total"], "ins": tot["ins"], "del": tot["del_"], "sub": tot["sub"],
                "ref_len": tot["ref_len"], "duration_weighted_wer": dw_num / dur_sum if dur_sum else None,
            },
            "legacy_whisper_naive": {
                "pooled_wer": leg_edits / leg_words if leg_words else None,
                "duration_weighted_wer": leg_dw_num / dur_sum if dur_sum else None,
                "edits": leg_edits, "ref_words": leg_words,
            },
            "frost_wer": {
                "pooled_wer": f_edits / f_words if f_words else None,
                "duration_weighted_wer": f_dw_num / dur_sum if dur_sum else None,
                "edits": f_edits, "ref_words": f_words,
            },
            "per_parent": pp,
            "changed_parents": changed_parents,
        }

    def join_from_chunks(self, chunk_texts):
        """chunk_texts: dict (pid, chunk_index) -> text. Returns join_map."""
        jm = {}
        for pid, rs in self.by.items():
            jm[pid] = " ".join((chunk_texts.get((pid, r["chunk_index"]), r.get("text")) or "").strip() for r in rs if (chunk_texts.get((pid, r["chunk_index"]), r.get("text")) or "").strip())
        return jm

if __name__ == "__main__":
    rows, offline, rescue, parents = load_e22()
    sc = FastOfficialScorer(rows, parents)
    # verify baseline cache reproduces official score_run exactly
    jm = sc.join_from_chunks({})
    res = sc.score_texts(jm, label="baseline_cache")
    print("baseline cache:", res["oasr_official"], res["legacy_whisper_naive"], res["frost_wer"])
    print("score_run base:", sc.baseline["baseline"]["oasr_official"], sc.baseline["baseline"]["legacy_whisper_naive"])
    assert abs(res["oasr_official"]["pooled_wer"] - sc.baseline["baseline"]["oasr_official"]["pooled_wer"]) < 1e-15
    assert abs(res["oasr_official"]["duration_weighted_wer"] - sc.baseline["baseline"]["oasr_official"]["duration_weighted_wer"]) < 1e-15
    assert abs(res["legacy_whisper_naive"]["pooled_wer"] - sc.baseline["baseline"]["legacy_whisper_naive"]["pooled_wer"]) < 1e-15
    assert abs(res["legacy_whisper_naive"]["duration_weighted_wer"] - sc.baseline["baseline"]["legacy_whisper_naive"]["duration_weighted_wer"]) < 1e-15
    print("baseline cache exact match OK")
