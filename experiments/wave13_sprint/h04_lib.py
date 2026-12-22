"""Shared data loading + fast exact OASR-fidelity scoring for Wave-13 H04.

Fast scorer uses the same normalizer (normalizer.data_utils.normalizer =
EnglishTextNormalizer) and kaldialign edit_distance(..., merge_compounds=True) as
experiments/score_earnings22_official.py:score_run, but skips the slow per-parent
legacy/frost passes. Verified identical pooled edits and per-parent edits to score_run.
"""
import json, gzip, os, sys, time
from pathlib import Path
from collections import Counter, defaultdict

TMP = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
WORK = TMP / "wave13_work"
for _p in (str(REPO), str(REPO / "experiments"), str(REPO / "experiments" / "whisper_normalizer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from normalizer import data_utils
from kaldialign import edit_distance


def load_jsonl(p):
    if str(p).endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


PARENTS_PATH = TMP / "earnings22_aa_chunked" / "earnings22_cleaned_aa_v1.jsonl"
RESCUE_PATH = TMP / "earnings22_aa_rescue_v1_ckpt" / "chunks.jsonl"
OFFLINE_PATH = TMP / "earnings22_aa_offline_ckpt.jsonl"
BASE_PATH = REPO / "results/regression/earnings22_aa_v1/chunks.jsonl.gz"


def load_all():
    parents = {r["id"]: r for r in load_jsonl(PARENTS_PATH)}
    rescue = load_jsonl(RESCUE_PATH)
    offline = load_jsonl(OFFLINE_PATH)
    base = load_jsonl(BASE_PATH)
    off_by = {r["chunk_ordinal"]: r for r in offline}
    base_by = {r["chunk_ordinal"]: r for r in base}
    pids = sorted(parents)
    by_parent = {pid: sorted([r for r in rescue if r["parent_id"] == pid], key=lambda r: int(r["chunk_index"])) for pid in pids}
    # durations: official score_run over chunk rows merges chunks and sums chunk dur_s
    dur = {pid: sum(float(r["dur_s"]) for r in by_parent[pid]) for pid in pids}
    ref_words = {pid: tuple(data_utils.normalizer(parents[pid]["transcript"]).split()) for pid in pids}
    return {"parents": parents, "rescue": rescue, "offline": offline, "base": base,
            "off_by": off_by, "base_by": base_by, "pids": pids, "by_parent": by_parent,
            "dur": dur, "ref_words": ref_words}


def merged_text(by_parent, pid, text_fn):
    cs = by_parent[pid]
    return " ".join(t for r in cs if (t := (text_fn(r) or "").strip()))


class FastScorer:
    def __init__(self, data):
        self.d = data
        self.pids = data["pids"]
        self.ref_words = data["ref_words"]
        self.dur = data["dur"]
        self.dur_sum = sum(self.dur.values())
        self.cache = {}

    def parent_edits(self, pid, merged_text_str):
        hyp = tuple(data_utils.normalizer(merged_text_str).split())
        c = edit_distance(self.ref_words[pid], hyp, merge_compounds=True)
        return c

    def score_texts(self, texts_by_pid):
        tot = ins = dele = sub = refn = 0
        dw_num = 0.0
        per = {}
        for pid in self.pids:
            c = self.parent_edits(pid, texts_by_pid[pid])
            per[pid] = c
            tot += c["total"]; ins += c["ins"]; dele += c["del"]; sub += c["sub"]; refn += c["ref_len"]
            dw_num += self.dur[pid] * c["err_rate"]
        return {"pooled": tot / refn, "dw": dw_num / self.dur_sum, "edits": tot,
                "ins": ins, "del": dele, "sub": sub, "ref_len": refn, "per_parent": per}

    def score_fn(self, fn):
        return self.score_texts({pid: merged_text(self.d["by_parent"], pid, fn) for pid in self.pids})


def build_triggers(data):
    """64 trigger rows with canonical R (rescued streaming) and W (offline whole-file)."""
    off_by = data["off_by"]; base_by = data["base_by"]
    trig = []
    for r in data["rescue"]:
        if r.get("rescued") is not True:
            continue
        o = off_by[r["chunk_ordinal"]]
        b = base_by[r["chunk_ordinal"]]
        trig.append({
            "ordinal": r["chunk_ordinal"],
            "parent_id": r["parent_id"],
            "chunk_index": int(r["chunk_index"]),
            "dur_s": float(r["dur_s"]),
            "accepted": r["text_source"] == "streaming",
            "text_source": r["text_source"],
            "rescue_count": int(r["rescue_count"]),
            "rescue_events": r["rescue_events"],
            "collapse_alert": r.get("collapse_alert"),
            "R": r["stream_text"],
            "W": o["text"],
            "row_text": r["text"],
            "n_tokens_stream": r["n_tokens"],
            "n_tokens_offline": o["n_tokens"],
            "R_eq_W": r["stream_text"] == o["text"],
            "raw": r,
            "offline_raw": o,
            "base_raw": b,
        })
    return trig
