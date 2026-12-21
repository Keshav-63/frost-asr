#!/usr/bin/env python3
"""Official-component Earnings22-Cleaned-AA scoring.

Uses the vendored official Open ASR Leaderboard normalizer + evaluator
(experiments/whisper_normalizer/normalizer == huggingface/open_asr_leaderboard@fc2f8dd5a42b):
  * data_utils.normalizer = EnglishTextNormalizer
  * eval_utils.merge_chunked_manifest: concatenate chunk predictions per parent_id by chunk_index
    and score against the parent cleaned transcript (ArtificialAnalysis/Earnings22-Cleaned-AA)
  * eval_utils.align_manifests / _align_pair: kaldialign edit_distance(..., merge_compounds=True)

Reports:
  * oasr_pooled: total errors / total ref words across the 6 parent calls (as score_manifests computes)
  * oasr_duration_weighted: sum(parent_duration * parent_wer) / sum(parent_duration) (AA methodology)
  * legacy_whisper_proxy: plain word Levenshtein after EnglishTextNormalizer (the old repo proxy)
  * frost: frost.wer normalizer (pooled and duration-weighted)
"""
from __future__ import annotations
import argparse, gzip, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "experiments" / "whisper_normalizer"), str(ROOT), str(ROOT / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)
from normalizer import eval_utils as eu  # noqa: E402
from normalizer.normalizer import EnglishTextNormalizer  # noqa: E402
from experiments.full_libri_bench import get_whisper_normalizer  # noqa: E402
from frost.wer import _edit_distance, corpus_wer  # noqa: E402

TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"
DEFAULT_PARENTS = TMP / "earnings22_aa_chunked" / "earnings22_cleaned_aa_v1.jsonl"


def _load_jsonl(path: Path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _is_chunk_rows(rows):
    return bool(rows) and "chunk_index" in rows[0] and "parent_id" in rows[0]


def score_run(rows, parents, *, text_field="text", label="run"):
    """Score chunk-level or parent-level rows. Returns dict with official + legacy metrics."""
    if _is_chunk_rows(rows):
        # official OASR manifest: chunk rows carry parent_id, chunk_index, duration, parent text, pred_text
        manifest = []
        for r in rows:
            pid = r["parent_id"]
            if pid not in parents:
                continue
            manifest.append({
                "parent_id": pid, "chunk_index": int(r["chunk_index"]),
                "duration": float(r.get("dur_s", r.get("duration")) or 0.0), "time": None,
                "text": parents[pid]["transcript"], "pred_text": (r.get(text_field) or ""),
            })
        merged = eu.merge_chunked_manifest(manifest)
    else:
        # parent-level rows: parent_id/text or id/text
        merged = []
        for r in rows:
            pid = r.get("parent_id", r.get("id"))
            if pid not in parents:
                continue
            merged.append({"parent_id": pid, "duration": float(r.get("dur_s", r.get("duration")) or parents[pid]["duration"]),
                           "time": None, "text": parents[pid]["transcript"], "pred_text": (r.get(text_field) or "")})
        merged.sort(key=lambda d: d["parent_id"])
    # official OASR alignment (normalizer + kaldialign merge_compounds=True), one manifest of 6 parent rows
    counts = eu.align_manifests([merged], language="en", multilingual=False, num_workers=1)[0]
    per_parent = []
    # align_manifests aggregates per manifest (one manifest -> totals only); compute per parent using _align_pair
    dur_sum = 0.0
    dw_num = 0.0
    wn = get_whisper_normalizer()
    legacy_edits = legacy_words = 0
    legacy_dw_num = 0.0
    f_edits = f_words = 0
    f_dw_num = 0.0
    from frost.wer import normalize as frost_norm
    for d in merged:
        c = eu._align_pair((d["text"], d["pred_text"], "en", False))
        dur = float(d["duration"] or 0.0)
        wer_p = float(c["err_rate"])
        dur_sum += dur
        dw_num += dur * wer_p
        rt = wn(d["text"]).split(); ht = wn(d["pred_text"]).split()
        le = _edit_distance(rt, ht); lw = len(rt)
        legacy_edits += le; legacy_words += lw
        legacy_dw_num += dur * (le / lw if lw else 0.0)
        fr = frost_norm(d["text"]).split(); fh = frost_norm(d["pred_text"]).split()
        fe = _edit_distance(fr, fh); fw = len(fr)
        f_edits += fe; f_words += fw
        f_dw_num += dur * (fe / fw if fw else 0.0)
        per_parent.append({
            "parent_id": d.get("parent_id", d.get("audio_filepath", "")), "duration_s": round(dur, 2),
            "oasr_ins": c["ins"], "oasr_del": c["del"], "oasr_sub": c["sub"], "oasr_edits": c["total"],
            "oasr_ref_len": c["ref_len"], "oasr_wer": wer_p,
            "legacy_whisper_edits": le, "legacy_whisper_ref_len": lw,
            "legacy_whisper_wer": (le / lw if lw else None),
            "frost_edits": fe, "frost_ref_len": fw, "frost_wer": (fe / fw if fw else None),
        })
    out = {
        "label": label, "n_parents": len(merged), "n_chunks": len(rows),
        "audio_s": dur_sum,
        "oasr_official": {
            "pooled_wer": counts["total"] / counts["ref_len"] if counts["ref_len"] else None,
            "total_edits": counts["total"], "ins": counts["ins"], "del": counts["del"], "sub": counts["sub"],
            "ref_len": counts["ref_len"],
            "duration_weighted_wer": dw_num / dur_sum if dur_sum else None,
        },
        "legacy_whisper_naive": {
            "pooled_wer": legacy_edits / legacy_words if legacy_words else None,
            "duration_weighted_wer": legacy_dw_num / dur_sum if dur_sum else None,
            "edits": legacy_edits, "ref_words": legacy_words,
        },
        "frost_wer": {
            "pooled_wer": f_edits / f_words if f_words else None,
            "duration_weighted_wer": f_dw_num / dur_sum if dur_sum else None,
            "edits": f_edits, "ref_words": f_words,
        },
        "per_parent": per_parent,
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", default=str(DEFAULT_PARENTS))
    ap.add_argument("--chunks-jsonl", action="append", required=True, help="chunk-level rows file (jsonl or jsonl.gz); use label=path")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    parents = {r["id"]: r for r in _load_jsonl(Path(args.parents))}
    results = {}
    for spec in args.chunks_jsonl:
        if "=" in spec and not Path(spec).exists():
            label, path = spec.split("=", 1)
        else:
            label, path = Path(spec).stem, spec
        rows = _load_jsonl(Path(path))
        # parent-level file (offline baseline ckpt may have chunk_ordinal/id fields): detect by keys
        if rows and not _is_chunk_rows(rows):
            # try map chunk ordinal? offline ckpt likely parent-level rows with id
            pass
        res = score_run(rows, parents, text_field=args.text_field, label=label)
        results[label] = res
        o = res["oasr_official"]; l = res["legacy_whisper_naive"]; f = res["frost_wer"]
        print(f"{label:24s} n={res['n_chunks']:4d} audio={res['audio_s']/3600:.3f}h | "
              f"OASR official pooled {100*o['pooled_wer']:.3f}% (edits {o['total_edits']}/{o['ref_len']} I{o['ins']}/D{o['del']}/S{o['sub']}) "
              f"dur-weighted {100*o['duration_weighted_wer']:.3f}% | legacy Whisper pooled {100*l['pooled_wer']:.3f}% dw {100*l['duration_weighted_wer']:.3f}% | "
              f"frost pooled {100*f['pooled_wer']:.3f}% dw {100*f['duration_weighted_wer']:.3f}%")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=1), encoding="utf-8")
        print("wrote", args.out_json)

if __name__ == "__main__":
    main()
