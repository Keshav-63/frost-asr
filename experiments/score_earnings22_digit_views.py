#!/usr/bin/env python3
"""Official OASR scoring of digit-bench chunk texts with the three §8.2 stop-time views.

Zero-ORT text/scoring only. Takes the finished end-to-end `final_pass=digit`
Earnings22-Cleaned-AA chunk rows (`chunks.jsonl`), verifies the texts against
`results/earnings22_aa_digit_v1.json`, applies the parent-scoped views from
`frost/view/itn.py`:

    views(texts) = chunk_boundary_view(
        [finance_acronym_view(t) for t in ticker_consensus_view(texts)]
    )

per parent over that parent's consecutive chunk texts (sorted by chunk_index),
then scores raw and transformed rows with the official `score_run` from
`experiments/score_earnings22_official.py` (vendored OASR normalizer +
kaldi-align merge_compounds=True; legacy Whisper proxy; frost.wer).

Also cross-checks the same view function on the baseline effective chunk rows
(`results/regression/earnings22_aa_v1/chunks.jsonl.gz`) against the known
combined official OASR anchor 7.5734% / 7.5902% (1166 edits).

No ORT/model inference. No existing tracked files are modified; writes only the
requested output JSON (`results/earnings22_digit_views_official.json`).
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.score_earnings22_official import score_run, _load_jsonl  # noqa: E402
from frost.view.itn import (  # noqa: E402
    _FINANCE_ACRONYMS,
    _FINANCE_ACRONYM_RE,
    _TICKER_WORD_RE,
    chunk_boundary_view,
    finance_acronym_view,
    ticker_consensus_view,
)

TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"
DEFAULT_DIGIT_CHUNKS = TMP / "wave13_work" / "earnings22_digit_ckpt" / "chunks.jsonl"
DEFAULT_DIGIT_SIGNATURE = TMP / "wave13_work" / "earnings22_digit_ckpt" / "run_signature.json"
DEFAULT_PARENTS = TMP / "earnings22_aa_chunked" / "earnings22_cleaned_aa_v1.jsonl"
DEFAULT_DIGIT_SUMMARY = ROOT / "results" / "earnings22_aa_digit_v1.json"
DEFAULT_BASELINE_CHUNKS = ROOT / "results" / "regression" / "earnings22_aa_v1" / "chunks.jsonl.gz"
DEFAULT_OUT = ROOT / "results" / "earnings22_digit_views_official.json"

VIEW_NAMES = ("acronym", "ticker", "boundary", "combined")
COMBINED_ORDER = "chunk_boundary_view([finance_acronym_view(t) for t in ticker_consensus_view(texts)])"
COMBINED_ALT_ORDER = "chunk_boundary_view(ticker_consensus_view([finance_acronym_view(t) for t in texts]))"


def pct(x, nd=5):
    return None if x is None else round(100.0 * x, nd)


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _group_parent_chunks(rows):
    """Group chunk rows per parent and sort each parent's chunks by chunk_index."""
    by_parent = defaultdict(list)
    for pos, r in enumerate(rows):
        by_parent[r["parent_id"]].append((int(r["chunk_index"]), pos, r))
    out = {}
    for pid in sorted(by_parent):
        items = sorted(by_parent[pid], key=lambda x: x[0])
        idxs = [x[0] for x in items]
        out[pid] = {
            "items": items,
            "contiguous_from_zero": idxs == list(range(len(idxs))),
            "n_chunks": len(items),
        }
    return out


def apply_view_texts(texts, view: str):
    """Apply one view (or the combined view) to one parent's ordered chunk texts."""
    texts = [t or "" for t in texts]
    if view == "acronym":
        return [finance_acronym_view(t) for t in texts]
    if view == "ticker":
        return ticker_consensus_view(texts)
    if view == "boundary":
        return chunk_boundary_view(texts)
    if view == "combined":
        return chunk_boundary_view([finance_acronym_view(t) for t in ticker_consensus_view(texts)])
    if view == "combined_alt":
        return chunk_boundary_view(ticker_consensus_view([finance_acronym_view(t) for t in texts]))
    raise ValueError(f"unknown view: {view}")


def build_transformed_rows(rows, view: str):
    """New dicts (all fields kept; only `text` changed), original row order preserved."""
    new_rows = [dict(r) for r in rows]
    groups = _group_parent_chunks(rows)
    for pid, g in groups.items():
        texts = [r["text"] for _, _, r in g["items"]]
        changed = apply_view_texts(texts, view)
        for (_, pos, _), new_text in zip(g["items"], changed):
            new_rows[pos]["text"] = new_text
    return new_rows


def _acronym_occurrences(old: str, new: str):
    """Exact allowlist matches that actually changed in `old`."""
    occ = []
    if old == new:
        return occ
    for m in _FINANCE_ACRONYM_RE.finditer(old):
        key = re.sub(r"\s+", " ", m.group(0).strip().lower())
        rep = _FINANCE_ACRONYMS.get(key, m.group(0))
        if rep != m.group(0):
            occ.append({"old": m.group(0), "new": rep, "span": [m.start(), m.end()]})
    return occ


def _ticker_occurrences(old: str, new: str):
    """Token-for-token rewrites; ticker view never adds/removes tokens."""
    if old == new:
        return []
    ot = [m.group(0) for m in _TICKER_WORD_RE.finditer(old)]
    nt = [m.group(0) for m in _TICKER_WORD_RE.finditer(new)]
    if len(ot) != len(nt):
        return [{"old": old, "new": new, "note": "token_count_changed"}]
    return [{"old": a, "new": b} for a, b in zip(ot, nt) if a != b]


def _snippet_diff(old: str, new: str, ctx: int = 70):
    out = []
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        a0, a1 = max(0, i1 - ctx), min(len(old), i2 + ctx)
        b0, b1 = max(0, j1 - ctx), min(len(new), j2 + ctx)
        out.append({
            "tag": tag,
            "old_pos": [i1, i2], "new_pos": [j1, j2],
            "old": old[i1:i2], "new": new[j1:j2],
            "old_snippet": old[a0:a1], "new_snippet": new[b0:b1],
        })
    return out


def compute_view_fires(rows):
    """Compute per-view fires, overlapping fires, and diff details per parent."""
    groups = _group_parent_chunks(rows)
    fires = {v: [] for v in VIEW_NAMES}
    per_chunk_views = defaultdict(list)
    per_chunk_occ = defaultdict(int)
    combined_changed_keys = set()
    combined_alt_keys = set()
    order_mismatches = []
    ticker_acronym_commute = True

    for pid, g in groups.items():
        items = g["items"]
        texts = [r["text"] for _, _, r in items]
        out = {v: apply_view_texts(texts, v) for v in (*VIEW_NAMES, "combined_alt")}

        # Explicit order checks (ticker vs acronym; combined alt order)
        tick_after_acr = ticker_consensus_view([finance_acronym_view(t) for t in texts])
        acr_after_tick = [finance_acronym_view(t) for t in ticker_consensus_view(texts)]
        if tick_after_acr != acr_after_tick:
            ticker_acronym_commute = False
        if out["combined"] != out["combined_alt"]:
            order_mismatches.append(pid)

        for k, (ci, pos, r) in enumerate(items):
            old = texts[k]
            key = (pid, ci)
            changed_here = []
            for v in ("acronym", "ticker", "boundary"):
                new = out[v][k]
                if new != old:
                    changed_here.append(v)
                    per_chunk_views[key].append(v)
                    rec = {
                        "parent_id": pid,
                        "chunk_index": ci,
                        "text_source": r.get("text_source"),
                        "char_diff": _snippet_diff(old, new),
                    }
                    if v == "acronym":
                        occ = _acronym_occurrences(old, new)
                        rec["occurrences"] = occ
                        rec["n_occurrences"] = len(occ)
                    elif v == "ticker":
                        occ = _ticker_occurrences(old, new)
                        rec["occurrences"] = occ
                        rec["n_occurrences"] = len(occ)
                    elif v == "boundary":
                        nxt = texts[k + 1] if k + 1 < len(texts) else ""
                        rec["next_chunk_index"] = items[k + 1][0] if k + 1 < len(items) else None
                        rec["old_prev_tail"] = old[-90:]
                        rec["new_prev_tail"] = new[-90:]
                        rec["next_head"] = (nxt or "")[:90]
                        rec["n_occurrences"] = 1
                    fires[v].append(rec)
                    per_chunk_occ[key] += rec.get("n_occurrences", 0)

            newc = out["combined"][k]
            if newc != old:
                combined_changed_keys.add(key)
                rec = {
                    "parent_id": pid,
                    "chunk_index": ci,
                    "text_source": r.get("text_source"),
                    "views": changed_here,
                    "n_occurrences": per_chunk_occ.get(key, 0),
                    "char_diff": _snippet_diff(old, newc),
                }
                fires["combined"].append(rec)
            if out["combined_alt"][k] != old:
                combined_alt_keys.add(key)

    union_keys = {k for k, v in per_chunk_views.items() if v}
    overlaps = [
        {"parent_id": pid, "chunk_index": ci, "views": views}
        for (pid, ci), views in sorted(per_chunk_views.items())
        if len(views) > 1
    ]

    def summarize(name):
        recs = fires[name]
        by_source = Counter(r.get("text_source") for r in recs)
        out = {
            "changed_chunks": len(recs),
            "changed_chunk_keys": [[r["parent_id"], r["chunk_index"]] for r in recs],
            "changed_text_sources": dict(sorted(by_source.items())),
            "occurrences_total": sum(r.get("n_occurrences", 0) for r in recs),
            "details": recs,
        }
        parents = Counter(r["parent_id"] for r in recs)
        out["changed_chunks_per_parent"] = dict(sorted(parents.items()))
        return out

    out_fires = {v: summarize(v) for v in VIEW_NAMES}
    out_fires["overlaps"] = {
        "n_chunks_changed_by_multiple_views": len(overlaps),
        "chunks": overlaps,
        "combined_equals_union_of_single_view_changes": combined_changed_keys == union_keys,
        "union_minus_combined": sorted([list(k) for k in (union_keys - combined_changed_keys)]),
        "combined_minus_union": sorted([list(k) for k in (combined_changed_keys - union_keys)]),
    }
    out_fires["order_checks"] = {
        "combined_plan_equals_acronym_then_ticker_then_boundary": (
            not order_mismatches and combined_changed_keys == combined_alt_keys
        ),
        "ticker_after_acronym_equals_acronym_after_ticker": ticker_acronym_commute,
        "parents_with_combined_order_mismatch": order_mismatches,
        "combined_plan_order": COMBINED_ORDER,
        "combined_alt_order": COMBINED_ALT_ORDER,
    }
    return out_fires


def compare_vs_ref(res, ref):
    """Compact deltas of a scored run vs a reference scored run (same rows/parents)."""
    o, ro = res["oasr_official"], ref["oasr_official"]
    l, rl = res["legacy_whisper_naive"], ref["legacy_whisper_naive"]
    f, rf = res["frost_wer"], ref["frost_wer"]
    ref_pp = {p["parent_id"]: p for p in ref["per_parent"]}
    pp = {}
    for p in res["per_parent"]:
        pid = p["parent_id"]
        q = ref_pp[pid]
        pp[pid] = {
            "ref_oasr_edits": q["oasr_edits"],
            "oasr_edits": p["oasr_edits"],
            "oasr_edits_delta": p["oasr_edits"] - q["oasr_edits"],
            "ref_oasr_wer_pct": round(100.0 * q["oasr_wer"], 5),
            "oasr_wer_pct": round(100.0 * p["oasr_wer"], 5),
            "oasr_wer_delta_pp": round(100.0 * (p["oasr_wer"] - q["oasr_wer"]), 5),
            "legacy_whisper_edits_delta": p["legacy_whisper_edits"] - q["legacy_whisper_edits"],
            "frost_edits_delta": p["frost_edits"] - q["frost_edits"],
        }
    worse = sorted(pid for pid, v in pp.items() if v["oasr_edits_delta"] > 0)
    better = sorted(pid for pid, v in pp.items() if v["oasr_edits_delta"] < 0)
    return {
        "oasr_pooled_wer_pct": pct(o["pooled_wer"]),
        "oasr_dw_wer_pct": pct(o["duration_weighted_wer"]),
        "oasr_edits": o["total_edits"],
        "oasr_ins": o["ins"], "oasr_del": o["del"], "oasr_sub": o["sub"], "oasr_ref_len": o["ref_len"],
        "oasr_delta_edits": o["total_edits"] - ro["total_edits"],
        "oasr_pooled_delta_pp": round(100.0 * (o["pooled_wer"] - ro["pooled_wer"]), 5),
        "oasr_dw_delta_pp": round(100.0 * (o["duration_weighted_wer"] - ro["duration_weighted_wer"]), 5),
        "legacy_pooled_wer_pct": pct(l["pooled_wer"]),
        "legacy_dw_wer_pct": pct(l["duration_weighted_wer"]),
        "legacy_edits": l["edits"],
        "legacy_delta_edits": l["edits"] - rl["edits"],
        "legacy_pooled_delta_pp": round(100.0 * (l["pooled_wer"] - rl["pooled_wer"]), 5),
        "legacy_dw_delta_pp": round(100.0 * (l["duration_weighted_wer"] - rl["duration_weighted_wer"]), 5),
        "frost_pooled_wer_pct": pct(f["pooled_wer"]),
        "frost_dw_wer_pct": pct(f["duration_weighted_wer"]),
        "frost_edits": f["edits"],
        "frost_delta_edits": f["edits"] - rf["edits"],
        "frost_pooled_delta_pp": round(100.0 * (f["pooled_wer"] - rf["pooled_wer"]), 5),
        "frost_dw_delta_pp": round(100.0 * (f["duration_weighted_wer"] - rf["duration_weighted_wer"]), 5),
        "per_parent": pp,
        "parents_worse": worse,
        "parents_better": better,
        "any_parent_worse": bool(worse),
        "no_parent_worse": not worse,
    }


def verify_digit_texts(rows, digit_summary_path: Path):
    groups = _group_parent_chunks(rows)
    summary = _load_json(digit_summary_path)
    summary_parents = {p["parent_id"]: p for p in summary["parents"]}
    per_parent = {}
    all_match = True
    mismatches = []
    for pid, g in groups.items():
        items = g["items"]
        texts = [r["text"] for _, _, r in items]
        hyp_join = " ".join(texts)
        v1_hyp = summary_parents[pid]["effective"]["hyp"]
        match = hyp_join == v1_hyp
        if not match:
            all_match = False
            # first diff position for diagnostics
            pos = next((i for i, (a, b) in enumerate(zip(hyp_join, v1_hyp)) if a != b), min(len(hyp_join), len(v1_hyp)))
            mismatches.append({
                "parent_id": pid, "first_diff_pos": pos,
                "chunk_join_len": len(hyp_join), "v1_hyp_len": len(v1_hyp),
                "chunk_join_snippet": hyp_join[max(0, pos - 40):pos + 80],
                "v1_snippet": v1_hyp[max(0, pos - 40):pos + 80],
            })
        per_parent[pid] = {
            "n_chunks": g["n_chunks"],
            "chunk_index_contiguous_from_zero": g["contiguous_from_zero"],
            "text_matches_digit_v1_effective_hyp": match,
            "text_sources": dict(sorted(Counter(r.get("text_source") for _, _, r in items).items())),
            "chunk_join_chars": len(hyp_join),
        }
        # also verify v1 effective edits vs legacy numbers for context
        if "ref_words" in summary_parents[pid]:
            per_parent[pid]["v1_effective_wer"] = summary_parents[pid]["effective"]["wer"]
            per_parent[pid]["v1_effective_edits"] = summary_parents[pid]["effective"]["edits"]
            per_parent[pid]["v1_ref_words"] = summary_parents[pid]["ref_words"]
    all_text_sources = Counter(r.get("text_source") for r in rows)
    return {
        "n_chunks": len(rows),
        "n_parents": len(groups),
        "text_source_counts": dict(sorted(all_text_sources.items())),
        "expected_text_source_counts": {"streaming": 180, "final_pass_whole": 97, "fallback_whole": 64},
        "text_source_counts_match_expected": dict(sorted(all_text_sources.items())) == {
            "fallback_whole": 64, "final_pass_whole": 97, "streaming": 180
        },
        "all_texts_match_digit_v1_effective_hyp": all_match,
        "mismatches": mismatches,
        "per_parent": per_parent,
    }


def score_and_compare(rows, parents, ref_res, label, out_scores):
    t0 = time.time()
    print(f"[score] {label} ...", flush=True)
    res = score_run(rows, parents, label=label)
    out_scores[label] = res
    dt = time.time() - t0
    o = res["oasr_official"]
    print(
        f"  done {label} in {dt:.1f}s: OASR pooled {100*o['pooled_wer']:.5f}% "
        f"dw {100*o['duration_weighted_wer']:.5f}% edits {o['total_edits']} "
        f"(I{o['ins']}/D{o['del']}/S{o['sub']}) legacy {100*res['legacy_whisper_naive']['pooled_wer']:.5f}% "
        f"frost {100*res['frost_wer']['pooled_wer']:.5f}%",
        flush=True,
    )
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--digit-chunks", default=str(DEFAULT_DIGIT_CHUNKS))
    ap.add_argument("--digit-signature", default=str(DEFAULT_DIGIT_SIGNATURE))
    ap.add_argument("--digit-summary", default=str(DEFAULT_DIGIT_SUMMARY))
    ap.add_argument("--parents", default=str(DEFAULT_PARENTS))
    ap.add_argument("--baseline-chunks", default=str(DEFAULT_BASELINE_CHUNKS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args(argv)

    parents = {r["id"]: r for r in _load_jsonl(Path(args.parents))}
    digit_rows = _load_jsonl(Path(args.digit_chunks))
    digit_verification = verify_digit_texts(digit_rows, Path(args.digit_summary))
    digit_fires = compute_view_fires(digit_rows)
    digit_signature = _load_json(Path(args.digit_signature)) if Path(args.digit_signature).exists() else None

    scores = {}
    digit_ref = score_and_compare(digit_rows, parents, None, "digit_raw", scores)
    digit_comparisons = {"raw": compare_vs_ref(digit_ref, digit_ref)}
    for view in ("acronym", "ticker", "boundary", "combined"):
        rows_v = build_transformed_rows(digit_rows, view)
        res_v = score_and_compare(rows_v, parents, digit_ref, f"digit_{view}", scores)
        digit_comparisons[view] = compare_vs_ref(res_v, digit_ref)

    baseline = None
    if not args.skip_baseline:
        base_rows = _load_jsonl(Path(args.baseline_chunks))
        base_fires = compute_view_fires(base_rows)
        base_scores = {}
        base_ref = score_and_compare(base_rows, parents, None, "baseline_raw", base_scores)
        base_comb_rows = build_transformed_rows(base_rows, "combined")
        base_comb = score_and_compare(base_comb_rows, parents, base_ref, "baseline_combined", base_scores)
        base_cmp = compare_vs_ref(base_comb, base_ref)
        base_raw_cmp = compare_vs_ref(base_ref, base_ref)
        known_base = {
            "raw": {"oasr_pooled_pct": 7.6448, "oasr_dw_pct": 7.6628, "oasr_edits": 1177},
            "combined": {"oasr_pooled_pct": 7.5734, "oasr_dw_pct": 7.5902, "oasr_edits": 1166},
        }
        matches_known = (
            base_ref["oasr_official"]["total_edits"] == 1177
            and abs(pct(base_ref["oasr_official"]["pooled_wer"], 7) - 7.64484) < 2e-4
            and abs(pct(base_ref["oasr_official"]["duration_weighted_wer"], 7) - 7.66277) < 2e-4
            and base_comb["oasr_official"]["total_edits"] == 1166
            and abs(pct(base_comb["oasr_official"]["pooled_wer"], 7) - 7.5734) < 2e-4
            and abs(pct(base_comb["oasr_official"]["duration_weighted_wer"], 7) - 7.5902) < 2e-4
        )
        baseline = {
            "inputs": {"chunks": str(args.baseline_chunks), "n_chunks": len(base_rows), "n_parents": len(_group_parent_chunks(base_rows))},
            "fires": base_fires,
            "scores": base_scores,
            "raw": base_raw_cmp,
            "combined_vs_raw": base_cmp,
            "known_anchors": known_base,
            "matches_known_combined_7.5734_7.5902": matches_known,
        }

    combined_cmp = digit_comparisons["combined"]
    raw_cmp = digit_comparisons["raw"]
    verdict = {
        "digit_raw_oasr_pooled_pct": raw_cmp["oasr_pooled_wer_pct"],
        "digit_raw_oasr_dw_pct": raw_cmp["oasr_dw_wer_pct"],
        "digit_raw_oasr_edits": raw_cmp["oasr_edits"],
        "digit_plus_views_oasr_pooled_pct": combined_cmp["oasr_pooled_wer_pct"],
        "digit_plus_views_oasr_dw_pct": combined_cmp["oasr_dw_wer_pct"],
        "digit_plus_views_oasr_edits": combined_cmp["oasr_edits"],
        "oasr_delta_edits": combined_cmp["oasr_delta_edits"],
        "oasr_pooled_delta_pp": combined_cmp["oasr_pooled_delta_pp"],
        "oasr_dw_delta_pp": combined_cmp["oasr_dw_delta_pp"],
        "combined_improves_over_digit": combined_cmp["oasr_delta_edits"] < 0,
        "any_parent_worse": combined_cmp["any_parent_worse"],
        "parents_worse": combined_cmp["parents_worse"],
        "parents_better": combined_cmp["parents_better"],
        "fires_acronym_chunks": digit_fires["acronym"]["changed_chunks"],
        "fires_ticker_chunks": digit_fires["ticker"]["changed_chunks"],
        "fires_boundary_chunks": digit_fires["boundary"]["changed_chunks"],
        "fires_combined_chunks": digit_fires["combined"]["changed_chunks"],
        "overlapping_fire_chunks": digit_fires["overlaps"]["n_chunks_changed_by_multiple_views"],
    }

    data = {
        "task": "Task 0.1 extension: official OASR scoring of digit-bench end-to-end chunk texts with §8.2 views",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "zero_ort_text_scoring_only": True,
        "caveat": "Official OASR component scoring (vendored HF open_asr_leaderboard normalizer + kaldialign merge_compounds=True) on Earnings22-Cleaned-AA-chunked; legacy is Whisper-normalized plain Levenshtein, frost is frost.wer. NOT a verified AA-WER v2.2 submission.",
        "config": {
            "digit_run_signature": digit_signature,
            "views_combined_order": COMBINED_ORDER,
            "views_parent_scoped": True,
            "views_applied_to": "text only; new row dicts keep all fields; stream_text untouched; original row order preserved; parents sorted by chunk_index",
            "views_source": "frost/view/itn.py",
        },
        "inputs": {
            "digit_chunks": str(args.digit_chunks),
            "digit_summary": str(args.digit_summary),
            "parents": str(args.parents),
            "baseline_chunks": str(args.baseline_chunks) if not args.skip_baseline else None,
        },
        "digit_text_verification": digit_verification,
        "digit": {
            "fires": digit_fires,
            "scores": scores,
            "comparisons_vs_raw_digit": digit_comparisons,
            "verdict": verdict,
        },
    }
    if baseline is not None:
        data["baseline_crosscheck"] = baseline

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    for name, c in digit_comparisons.items():
        print(
            f"digit + {name:8s}: pooled {c['oasr_pooled_wer_pct']:.5f}% dw {c['oasr_dw_wer_pct']:.5f}% "
            f"edits {c['oasr_edits']} (delta {c['oasr_delta_edits']:+d}, {c['oasr_pooled_delta_pp']:+.5f} pp) "
            f"legacy {c['legacy_edits']} ({c['legacy_delta_edits']:+d}) frost {c['frost_edits']} ({c['frost_delta_edits']:+d}) "
            f"worse={c['parents_worse']}",
            flush=True,
        )
    if baseline is not None:
        bc = baseline["combined_vs_raw"]
        print(
            f"baseline combined: pooled {bc['oasr_pooled_wer_pct']:.5f}% dw {bc['oasr_dw_wer_pct']:.5f}% "
            f"edits {bc['oasr_edits']} (delta {bc['oasr_delta_edits']:+d}) matches_known={baseline['matches_known_combined_7.5734_7.5902']}",
            flush=True,
        )
    print("wrote", out_path, flush=True)
    return data


if __name__ == "__main__":
    main()
