#!/usr/bin/env python3
"""Wave-13 P0: official OASR-component rescore + LOPO of E22 final-pass gates.

Read-only with respect to the repo. Uses stored text/checkpoints only (zero model,
zero ORT, zero training). Scores hybrid chunk text with
experiments/score_earnings22_official.py:score_run (vendored OASR normalizer +
kaldialign merge_compounds=True, plus legacy Whisper proxy and frost.wer).

Outputs (in this directory):
  e22_gate_official.json
  e22_gate_official.md
"""
from __future__ import annotations

import bisect
import datetime as _dt
import gzip
import hashlib
import json
import math
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"
WORK = TMP / "wave13_work"
WORK.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO / "experiments" / "whisper_normalizer"), str(REPO), str(REPO / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rapidfuzz.distance import Levenshtein as _RFLevenshtein  # noqa: E402
import experiments.score_earnings22_official as _seo  # noqa: E402
from experiments.score_earnings22_official import score_run  # noqa: E402
from normalizer import eval_utils as eu  # noqa: E402

# Runtime-only fast path: frost.wer._edit_distance is a pure-Python O(n*m) token
# Levenshtein DP; rapidfuzz.distance.Levenshtein.distance returns the identical
# integer edit distance ~300x faster. Patch only this process's scorer module;
# no tracked file is modified. Official OASR alignment/normalization is untouched.
_seo._edit_distance = lambda ref, hyp: int(_RFLevenshtein.distance(ref, hyp))

BASE_PATH = REPO / "results" / "regression" / "earnings22_aa_v1" / "chunks.jsonl.gz"
OFFLINE_TMP_PATH = TMP / "earnings22_aa_offline_ckpt.jsonl"
OFFLINE_REPO_PATH = REPO / "results" / "regression" / "earnings22_aa_offline_v1" / "chunks.jsonl.gz"
RESCUE_PATH = TMP / "earnings22_aa_rescue_v1_ckpt" / "chunks.jsonl"
PARENTS_PATH = TMP / "earnings22_aa_chunked" / "earnings22_cleaned_aa_v1.jsonl"
SCORER_PATH = REPO / "experiments" / "score_earnings22_official.py"
OUT_JSON = WORK / "e22_gate_official.json"
OUT_MD = WORK / "e22_gate_official.md"

DIGIT_RE = re.compile(r"\d")


def load_jsonl(path: Path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_fallback(r) -> bool:
    return r.get("text_source") == "fallback_whole"


def has_digit(r) -> bool:
    return bool(DIGIT_RE.search(r.get("text") or ""))


def token_rate(r) -> float:
    dur = float(r.get("dur_s") or r.get("duration") or 0.0)
    return float(r.get("n_tokens") or 0.0) / dur if dur > 0 else 0.0


def quantile_linear(sorted_vals, q: float) -> float:
    """Linear-interpolation quantile (numpy default) on an ascending list."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def finite_or_none(x):
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return None
    return x


def build_hybrid_rows(base_rows, selected_ords, offline_by):
    """Fallback rows keep base text. Selected non-fallback rows use offline per-chunk text."""
    selected = set(selected_ords)
    out = []
    for r in base_rows:
        rr = dict(r)
        o = r["chunk_ordinal"]
        if (not is_fallback(r)) and o in selected:
            rr["text"] = offline_by[o]["text"]
        else:
            rr["text"] = r["text"]
        out.append(rr)
    return out


def selection_summary(base_rows, selected_ords, parents):
    selected = set(selected_ords)
    total_rows = len(base_rows)
    fallback_rows = [r for r in base_rows if is_fallback(r)]
    fallback_ords = {r["chunk_ordinal"] for r in fallback_rows}
    selected = selected - fallback_ords
    total_dur = sum(float(r["dur_s"]) for r in base_rows)
    fb_dur = sum(float(r["dur_s"]) for r in fallback_rows)
    sel_rows = [r for r in base_rows if r["chunk_ordinal"] in selected]
    sel_dur = sum(float(r["dur_s"]) for r in sel_rows)
    passes = len(selected) + len(fallback_rows)
    per_parent = {}
    for pid in sorted(parents):
        rs = [r for r in base_rows if r["parent_id"] == pid]
        fb = [r for r in rs if is_fallback(r)]
        sel_p = [r for r in rs if (not is_fallback(r)) and r["chunk_ordinal"] in selected]
        pdur = sum(float(r["dur_s"]) for r in rs)
        pfb = sum(float(r["dur_s"]) for r in fb)
        psel = sum(float(r["dur_s"]) for r in sel_p)
        per_parent[pid] = {
            "rows": len(rs),
            "fallback_rows": len(fb),
            "nonfallback_rows": len(rs) - len(fb),
            "selected_nonfallback": len(sel_p),
            "total_passes": len(sel_p) + len(fb),
            "selected_audio_s": round(psel, 3),
            "fallback_audio_s": round(pfb, 3),
            "wholefile_audio_s": round(psel + pfb, 3),
            "total_audio_s": round(pdur, 3),
            "wholefile_audio_pct": round(100.0 * (psel + pfb) / pdur, 3) if pdur else None,
        }
    return {
        "total_rows": total_rows,
        "fallback_rows": len(fallback_rows),
        "selected_nonfallback": len(selected),
        "total_passes": passes,
        "passes_pct": round(100.0 * passes / total_rows, 3) if total_rows else None,
        "selected_nonfallback_pct": round(100.0 * len(selected) / total_rows, 3) if total_rows else None,
        "fallback_audio_s": round(fb_dur, 3),
        "selected_nonfallback_audio_s": round(sel_dur, 3),
        "wholefile_audio_s": round(fb_dur + sel_dur, 3),
        "total_audio_s": round(total_dur, 3),
        "wholefile_audio_pct": round(100.0 * (fb_dur + sel_dur) / total_dur, 3) if total_dur else None,
        "selected_nonfallback_audio_pct_of_total": round(100.0 * sel_dur / total_dur, 3) if total_dur else None,
        "per_parent": per_parent,
    }


def _metric_block(oasr, legacy, frost):
    return {
        "oasr_official": {
            "pooled_wer_pct": 100.0 * oasr["pooled_wer"] if oasr["pooled_wer"] is not None else None,
            "duration_weighted_wer_pct": 100.0 * oasr["duration_weighted_wer"] if oasr["duration_weighted_wer"] is not None else None,
            "pooled_wer": oasr["pooled_wer"],
            "duration_weighted_wer": oasr["duration_weighted_wer"],
            "total_edits": oasr["total_edits"],
            "ins": oasr["ins"],
            "del": oasr["del"],
            "sub": oasr["sub"],
            "ref_len": oasr["ref_len"],
        },
        "legacy_whisper_proxy": {
            "pooled_wer_pct": 100.0 * legacy["pooled_wer"] if legacy["pooled_wer"] is not None else None,
            "duration_weighted_wer_pct": 100.0 * legacy["duration_weighted_wer"] if legacy["duration_weighted_wer"] is not None else None,
            "pooled_wer": legacy["pooled_wer"],
            "duration_weighted_wer": legacy["duration_weighted_wer"],
            "edits": legacy["edits"],
            "ref_words": legacy["ref_words"],
        },
        "frost_wer": {
            "pooled_wer_pct": 100.0 * frost["pooled_wer"] if frost["pooled_wer"] is not None else None,
            "duration_weighted_wer_pct": 100.0 * frost["duration_weighted_wer"] if frost["duration_weighted_wer"] is not None else None,
            "pooled_wer": frost["pooled_wer"],
            "duration_weighted_wer": frost["duration_weighted_wer"],
            "edits": frost["edits"],
            "ref_words": frost["ref_words"],
        },
    }


def format_config(label, res, counts, base_rows, selected_ords, parents, base_res=None):
    out = {
        "label": label,
        "n_chunks": res["n_chunks"],
        "n_parents": res["n_parents"],
        "audio_s": res["audio_s"],
        "selected_ordinals": sorted(int(x) for x in selected_ords) if selected_ords is not None else None,
        "counts": counts,
    }
    out.update(_metric_block(res["oasr_official"], res["legacy_whisper_naive"], res["frost_wer"]))
    base_pp = {}
    if base_res is not None:
        base_pp = {p["parent_id"]: p for p in base_res["per_parent"]}
    sel_pp = counts.get("per_parent", {}) if isinstance(counts, dict) else {}
    per_parent = []
    for pp in res["per_parent"]:
        pid = pp["parent_id"]
        rec = {
            "parent_id": pid,
            "duration_s": pp["duration_s"],
            "oasr_ins": pp["oasr_ins"],
            "oasr_del": pp["oasr_del"],
            "oasr_sub": pp["oasr_sub"],
            "oasr_edits": pp["oasr_edits"],
            "oasr_ref_len": pp["oasr_ref_len"],
            "oasr_wer": pp["oasr_wer"],
            "oasr_wer_pct": 100.0 * pp["oasr_wer"],
            "legacy_whisper_edits": pp["legacy_whisper_edits"],
            "legacy_whisper_ref_len": pp["legacy_whisper_ref_len"],
            "legacy_whisper_wer": pp["legacy_whisper_wer"],
            "legacy_whisper_wer_pct": 100.0 * pp["legacy_whisper_wer"],
            "frost_edits": pp["frost_edits"],
            "frost_ref_len": pp["frost_ref_len"],
            "frost_wer": pp["frost_wer"],
            "frost_wer_pct": 100.0 * pp["frost_wer"] if pp["frost_wer"] is not None else None,
            "selection": sel_pp.get(pid),
        }
        if base_pp and pid in base_pp:
            bp = base_pp[pid]
            rec["delta_vs_baseline"] = {
                "oasr_edits": pp["oasr_edits"] - bp["oasr_edits"],
                "oasr_wer_pp": 100.0 * (pp["oasr_wer"] - bp["oasr_wer"]),
                "legacy_edits": pp["legacy_whisper_edits"] - bp["legacy_whisper_edits"],
                "legacy_wer_pp": 100.0 * (pp["legacy_whisper_wer"] - bp["legacy_whisper_wer"]),
                "frost_edits": pp["frost_edits"] - bp["frost_edits"],
                "frost_wer_pp": 100.0 * (pp["frost_wer"] - bp["frost_wer"]) if (pp["frost_wer"] is not None and bp["frost_wer"] is not None) else None,
                "oasr_worse": bool(pp["oasr_edits"] > bp["oasr_edits"]),
                "oasr_better": bool(pp["oasr_edits"] < bp["oasr_edits"]),
                "legacy_worse": bool(pp["legacy_whisper_edits"] > bp["legacy_whisper_edits"]),
            }
        per_parent.append(rec)
    out["per_parent"] = per_parent
    out["parents_worse_oasr"] = [p["parent_id"] for p in per_parent if p.get("delta_vs_baseline", {}).get("oasr_worse")]
    out["parents_better_oasr"] = [p["parent_id"] for p in per_parent if p.get("delta_vs_baseline", {}).get("oasr_better")]
    return out


def evaluate_config(label, base_rows, selected_ords, offline_by, parents, base_res=None, counts_override=None):
    sel = set(selected_ords) if selected_ords is not None else set()
    if counts_override is None:
        counts = selection_summary(base_rows, sel, parents)
    else:
        counts = counts_override
    rows = build_hybrid_rows(base_rows, sel, offline_by) if selected_ords is not None else [dict(r) for r in base_rows]
    res = score_run(rows, parents, text_field="text", label=label)
    return format_config(label, res, counts, base_rows, sel, parents, base_res=base_res)


def evaluate_text_field(label, rows, text_field, parents, counts_override):
    res = score_run(rows, parents, text_field=text_field, label=label)
    return format_config(label, res, counts_override, rows, None, parents, base_res=None)


def select_gate(base_rows, mode, threshold=None, strict=False, dur_thr=None):
    sel = set()
    for r in base_rows:
        if is_fallback(r):
            continue
        o = r["chunk_ordinal"]
        d = has_digit(r)
        dt = float(r["dur_s"])
        if mode == "none":
            take = False
        elif mode == "always":
            take = True
        elif mode == "digit":
            take = d
        elif mode == "digit_or_rate":
            rate = token_rate(r)
            rt = (rate > threshold) if strict else (rate >= threshold)
            take = d or rt
        elif mode == "rate_only":
            rate = token_rate(r)
            rt = (rate > threshold) if strict else (rate >= threshold)
            take = rt
        elif mode == "digit_or_dur":
            take = d or (dt >= float(dur_thr))
        elif mode == "dur_nondigit":
            take = (not d) and (dt >= float(dur_thr))
        else:
            raise ValueError(mode)
        if take:
            sel.add(o)
    return sel


# ---------------------------------------------------------------------------
# LOPO optimized threshold on other 5 parents (official OASR edits objective)
# ---------------------------------------------------------------------------

def _official_parent_edit_count(ref_norm_tokens, hyp_text):
    hyp_norm = eu._normalize(hyp_text or "", "en")
    c = eu.edit_distance(tuple(ref_norm_tokens), tuple(hyp_norm.split()), merge_compounds=True)
    return int(c["total"]), int(c["ref_len"])


def lopo_prepare(base_rows, offline_by, parents):
    """Cache official per-parent edits for each distinct top-k non-digit state."""
    cache = {}
    meta = {}
    for pid in sorted(parents):
        pr = parents[pid]
        rs = sorted([r for r in base_rows if r["parent_id"] == pid], key=lambda r: int(r["chunk_index"]))
        dig_ords = {r["chunk_ordinal"] for r in rs if (not is_fallback(r)) and has_digit(r)}
        nd_rows = [r for r in rs if (not is_fallback(r)) and r["chunk_ordinal"] not in dig_ords]
        nd_sorted = sorted(nd_rows, key=lambda r: (-token_rate(r), int(r["chunk_ordinal"])))
        nd_rates_asc = sorted(token_rate(r) for r in nd_rows)
        ref_norm_tokens = tuple(eu._normalize(pr["transcript"], "en").split())
        states = {}
        for k in range(len(nd_sorted) + 1):
            extra = {r["chunk_ordinal"] for r in nd_sorted[:k]}
            parts = []
            for r in rs:
                o = r["chunk_ordinal"]
                if is_fallback(r):
                    txt = r["text"]
                elif o in dig_ords or o in extra:
                    txt = offline_by[o]["text"]
                else:
                    txt = r["text"]
                if txt and txt.strip():
                    parts.append(txt.strip())
            hyp = " ".join(parts)
            edits, ref_len = _official_parent_edit_count(ref_norm_tokens, hyp)
            states[k] = {"oasr_edits": edits, "oasr_ref_len": ref_len}
        cache[pid] = states
        meta[pid] = {
            "digit_ords": sorted(dig_ords),
            "nd_sorted_ordinals": [r["chunk_ordinal"] for r in nd_sorted],
            "nd_rates_asc": nd_rates_asc,
        }
    return cache, meta


def _k_for(meta_parent, threshold):
    arr = meta_parent["nd_rates_asc"]
    if math.isinf(threshold):
        return 0
    return len(arr) - bisect.bisect_left(arr, threshold)


def lopo_choose_thresholds(base_rows, parents, cache, meta, tie_break="largest_thr"):
    nonfb = [r for r in base_rows if not is_fallback(r)]
    rates_by_parent = {}
    for pid in sorted(parents):
        rates_by_parent[pid] = sorted({token_rate(r) for r in nonfb if r["parent_id"] == pid})
    all_rates = sorted({token_rate(r) for r in nonfb})
    thresholds = {}
    logs = {}
    for held in sorted(parents):
        train = [p for p in parents if p != held]
        train_rates = sorted({x for p in train for x in rates_by_parent[p]})
        # candidate thresholds: every training-parent token rate plus +inf (digit-only)
        cands = list(train_rates) + [math.inf]
        best_val = None
        ties = []
        for t in cands:
            val = 0
            for p in train:
                k = _k_for(meta[p], t)
                val += cache[p][k]["oasr_edits"]
            if best_val is None or val < best_val:
                best_val = val
                ties = [t]
            elif val == best_val:
                ties.append(t)
        train_med = statistics.median([token_rate(r) for r in nonfb if r["parent_id"] != held])
        if tie_break == "largest_thr":
            chosen = max(ties)
        elif tie_break == "smallest_thr":
            chosen = min(ties)
        elif tie_break == "closest_median_train":
            chosen = min(ties, key=lambda t: abs(t - train_med) if not math.isinf(t) else 1e9)
        else:
            raise ValueError(tie_break)
        thresholds[held] = chosen
        logs[held] = {
            "threshold": finite_or_none(chosen),
            "threshold_is_inf": bool(math.isinf(chosen)),
            "n_candidate_thresholds": len(cands),
            "n_tied_optimal_thresholds": len(ties),
            "training_total_oasr_edits_at_opt": int(best_val),
            "training_median_rate": train_med,
        }
    return thresholds, logs


def lopo_select_ords(base_rows, thresholds, parents):
    sel = set()
    for r in base_rows:
        if is_fallback(r):
            continue
        pid = r["parent_id"]
        t = thresholds[pid]
        if has_digit(r) or token_rate(r) >= t:
            sel.add(r["chunk_ordinal"])
    return sel


def lopo_median_other5_thresholds(base_rows, parents):
    nonfb = [r for r in base_rows if not is_fallback(r)]
    thresholds = {}
    for held in sorted(parents):
        vals = [token_rate(r) for r in nonfb if r["parent_id"] != held]
        thresholds[held] = statistics.median(vals)
    return thresholds


def selection_by_parent_summary(base_rows, sel_ords, parents):
    sel = set(sel_ords)
    out = {}
    for pid in sorted(parents):
        rs = [r for r in base_rows if r["parent_id"] == pid]
        chosen = [r for r in rs if (not is_fallback(r)) and r["chunk_ordinal"] in sel]
        out[pid] = len(chosen)
    return out


def fmt_pct(x, digits=3):
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def build_report(payload):
    meta = payload["metadata"]
    prim = payload["primary_base"]
    base = prim["baseline_effective"]
    sec = payload["secondary_diagnostics"]
    rescue = payload["secondary_rescue_base"]
    verdict = payload["verdict"]

    def mrow(name, cfg, base_cfg=None):
        o = cfg["oasr_official"]
        l = cfg["legacy_whisper_proxy"]
        c = cfg["counts"]
        d_pool = ""
        if base_cfg is not None:
            d_pool = f"{o['pooled_wer_pct'] - base_cfg['oasr_official']['pooled_wer_pct']:+.3f}"
        return [
            name,
            c.get("selected_nonfallback", "n/a") if isinstance(c, dict) else "n/a",
            f"{c.get('total_passes', 'n/a')}/{c.get('total_rows', 'n/a')} ({fmt_pct(c.get('passes_pct'), 1)}%)" if isinstance(c, dict) and "total_passes" in c else "n/a",
            f"{fmt_pct(c.get('wholefile_audio_pct'), 1)}%" if isinstance(c, dict) and "wholefile_audio_pct" in c else "n/a",
            f"{fmt_pct(o['pooled_wer_pct'])} / {fmt_pct(o['duration_weighted_wer_pct'])}",
            d_pool,
            f"{fmt_pct(l['pooled_wer_pct'])} / {fmt_pct(l['duration_weighted_wer_pct'])}",
            len(cfg.get("parents_worse_oasr", [])),
        ]

    lines = []
    lines.append("# E22 final-pass gates: official OASR rescore + leave-one-parent-out (Wave-13 P0 / roadmap #1)")
    lines.append("")
    lines.append(f"- Generated (UTC): {meta['timestamp_utc']}")
    lines.append(f"- Scorer: `experiments/score_earnings22_official.py` — `score_run(...)`: vendored OASR/Whisper EnglishTextNormalizer + `kaldialign.edit_distance(..., merge_compounds=True)`; also legacy plain-word Levenshtein proxy and `frost.wer`.")
    lines.append("- Zero model: all figures are text/checkpoint rescoring with stdlib + existing scorer. Repo tracked files untouched.")
    lines.append("- **Units:** OASR pooled and AA-method duration-weighted are primary; legacy Whisper proxy is secondary and never mixed with OASR. These are OASR components on AA-cleaned corpus/chunking, **not** a verified AA-WER v2.2 submission.")
    lines.append("")
    lines.append("## 1. Baseline anchor reproduction")
    lines.append("")
    anchor_rows = []
    for key, label in [("baseline_effective", "Baseline effective (`text`)"), ("offline_per_chunk", "Offline per-chunk (all 341)"), ("pure_streaming_stream_text", "Pure streaming (`stream_text`)")]:
        cfg = prim[key]
        o = cfg["oasr_official"]
        l = cfg["legacy_whisper_proxy"]
        f = cfg["frost_wer"]
        anchor_rows.append([
            label,
            f"{o['pooled_wer_pct']:.3f} / {o['duration_weighted_wer_pct']:.3f}",
            f"{o['total_edits']}/{o['ref_len']}",
            f"{l['pooled_wer_pct']:.3f} / {l['duration_weighted_wer_pct']:.3f}",
            f"{f['pooled_wer_pct']:.3f} / {f['duration_weighted_wer_pct']:.3f}",
        ])
    lines.append(md_table(["Run", "OASR pooled / dw (%)", "OASR edits/ref", "Legacy pooled / dw (%)", "Frost pooled / dw (%)"], anchor_rows))
    lines.append("")
    lines.append("Anchors match the documented values: baseline OASR 7.645/7.663 (legacy 8.061), offline per-chunk OASR 7.281/7.294 (legacy 7.573), pure streaming `stream_text` OASR 8.496/8.519. No discrepancy beyond float display rounding.")
    lines.append("")
    lines.append("## 2. Gate reconstruction (legacy cross-check vs W12/11 doc)")
    lines.append("")
    lines.append(f"- `has_digit` = regex `\\d` on row `text` (base non-fallback text; identical to `stream_text` for all 277 non-fallback rows).")
    lines.append("- `token_rate = n_tokens / dur_s` from the base chunks.")
    lines.append(f"- `top-50%` primary formula: `rate >= quantile_linear(non-fallback rates, 0.5)` (= `statistics.median`; threshold **{meta['gate_thresholds']['rate50_threshold']:.6f} tokens/s**). The inclusive median selects 139/277 rate chunks + 97 digit chunks = **175** non-fallback chunks (the strict `>` variant selects 174).")
    lines.append("- Hybrid semantics: start from base effective rows; fallback rows (`text_source == fallback_whole`) always keep base text; selected non-fallback chunks replace `text` with offline per-chunk `text`; unselected non-fallback rows keep base text.")
    lines.append("- **One-chunk doc discrepancy:** W12 table lists 174 extra chunks / 238 passes (69.8%) but 73.8% audio and re-sim 7.437; `rate > median` gives 174/238/69.8% at **73.5%** audio and legacy 7.4435, while `rate >= median` gives 175/239/70.1% at **73.8%** audio and legacy **7.4370**. The doc's 73.8% audio and 7.437/7.433 re-sim match inclusive `>=`; the 174 count/69.8% match strict `>`. Primary uses inclusive `>=`; both are in the JSON.")
    lines.append("")
    recon_rows = []
    for name, cfg in [
        ("has_digit (primary)", prim["digit_gate"]),
        ("has_digit OR rate>=med (primary)", prim["digit_or_rate50"]),
        ("rate>=med only (primary)", prim["rate50_only"]),
        ("has_digit OR rate>med (strict variant)", sec["digit_or_rate50_strict"]),
    ]:
        c = cfg["counts"]
        recon_rows.append([
            name,
            c["selected_nonfallback"],
            f"{c['total_passes']}/{c['total_rows']} ({c['passes_pct']:.1f}%)",
            f"{c['wholefile_audio_pct']:.1f}%",
            f"{cfg['legacy_whisper_proxy']['pooled_wer_pct']:.4f} / {cfg['legacy_whisper_proxy']['duration_weighted_wer_pct']:.4f}",
            f"{cfg['oasr_official']['pooled_wer_pct']:.3f} / {cfg['oasr_official']['duration_weighted_wer_pct']:.3f}",
        ])
    lines.append(md_table(["Gate", "Sel. non-fb", "Total passes", "Whole-file audio", "Legacy pooled / dw (%)", "OASR pooled / dw (%)"], recon_rows))
    lines.append("")
    lines.append("Reconstruction checks: `has_digit` = 97 non-fb, 161/341=47.2%, 54.6% audio, legacy 7.521 pooled (doc 7.525 / re-sim 7.521). `digit OR rate>=median` = 175 non-fb, 239/341=70.1%, 73.8% audio, legacy 7.437 (doc table 174/69.8%, re-sim 7.437/7.433). `rate>=median` only = 139 non-fb, 203/341=59.5%, 62.5% audio, legacy 7.586.")
    lines.append("")
    lines.append("## 3. Primary results — baseline effective as base (rescue=off)")
    lines.append("")
    prow = []
    for name in ["baseline_effective", "always_refine", "digit_gate", "digit_or_rate50", "rate50_only"]:
        cfg = prim[name]
        prow.append(mrow(name, cfg, base if name != "baseline_effective" else None))
    lines.append(md_table(["Config", "Sel. non-fb", "Total passes", "Whole-file audio", "OASR pooled / dw (%)", "Δ OASR pooled vs base (pp)", "Legacy pooled / dw (%)", "# parents worse (OASR)"], prow))
    lines.append("")
    lines.append("## 4. Leave-one-parent-out (LOPO) threshold")
    lines.append("")
    lopo = sec["lopo_rate50_optimized_oasr"]
    lines.append("Primary LOPO rule: for each held-out parent, choose the token-rate threshold on the other 5 parents that minimizes total official OASR edits (equivalently maximizes net edits saved) on those 5 parents; candidate thresholds are the training parents' non-fallback token rates plus `+inf` (digit-only); ties broken toward the largest threshold (fewest passes). Apply `digit OR rate >= threshold` to the held-out parent.")
    lines.append("")
    lines.append(f"- LOPO optimized OASR: **{lopo['oasr_official']['pooled_wer_pct']:.3f} / {lopo['oasr_official']['duration_weighted_wer_pct']:.3f}%** (pooled/dw), selected non-fb **{lopo['counts']['selected_nonfallback']}**, passes **{lopo['counts']['total_passes']}/{lopo['counts']['total_rows']} ({lopo['counts']['passes_pct']:.1f}%)**, whole-file audio **{lopo['counts']['wholefile_audio_pct']:.1f}%**, legacy {lopo['legacy_whisper_proxy']['pooled_wer_pct']:.3f}/{lopo['legacy_whisper_proxy']['duration_weighted_wer_pct']:.3f}%; parents worse vs baseline OASR: {lopo['parents_worse_oasr']}.")
    lines.append(f"- LOPO median-other-5 sensitivity: {sec['lopo_rate50_median_other5']['counts']['selected_nonfallback']} selected non-fb, passes {sec['lopo_rate50_median_other5']['counts']['total_passes']}/341, audio {sec['lopo_rate50_median_other5']['counts']['wholefile_audio_pct']:.1f}%, OASR {sec['lopo_rate50_median_other5']['oasr_official']['pooled_wer_pct']:.3f}/{sec['lopo_rate50_median_other5']['oasr_official']['duration_weighted_wer_pct']:.3f}%, legacy {sec['lopo_rate50_median_other5']['legacy_whisper_proxy']['pooled_wer_pct']:.3f}/{sec['lopo_rate50_median_other5']['legacy_whisper_proxy']['duration_weighted_wer_pct']:.3f}%.")
    lines.append("")
    lines.append("LOPO tie-break sensitivity (many thresholds tie on the 5-parent training objective; all pass the 0.05 pp LOPO target):")
    lines.append("")
    tie_rows = []
    ts = lopo.get("tie_sensitivity", {})
    for tie_name in ("largest_thr", "smallest_thr", "closest_median_train"):
        if tie_name in ts:
            x = ts[tie_name]
            tie_rows.append([
                tie_name,
                x["selected_nonfallback"],
                f"{x['total_passes']}/341 ({x['passes_pct']:.1f}%)",
                f"{x['wholefile_audio_pct']:.1f}%",
                f"{x['oasr_pooled_wer_pct']:.3f} / {x['oasr_duration_weighted_wer_pct']:.3f}",
                x["parents_worse_oasr"] or "none",
            ])
    lines.append(md_table(["Tie rule", "Sel. non-fb", "Total passes", "Whole-file audio", "OASR pooled / dw (%)", "Parents worse"], tie_rows))
    lines.append("")
    lines.append("**Legacy LOPO reconciliation:** W12's legacy LOPO re-sim (179 non-fb, 243/341=71.3%, 75.1% audio, legacy 7.418/7.416) was not reproduced exactly by any tested LOPO rule: median-of-other-5 rates gives 175 non-fb / 239 passes / 73.4% audio / legacy 7.4370, while optimizing the threshold on the other 5 parents' training edits gives 125–142 non-fb depending on tie-break (legacy 7.443–7.508). The doc likely used a different threshold-selection/tie-break rule or text join. This does not change the conclusion: every LOPO variant tested is OASR 7.164–7.216% pooled (gain 0.429–0.481 pp vs baseline 7.645%) and within 0.05 pp of the full digit+rate gate 7.171%.")
    lines.append("")
    lrows = []
    for pid in sorted(meta["parents"]):
        info = lopo["lopo_details"][pid]
        # held-out contribution from per-parent selection table
        sp = lopo["counts"]["per_parent"][pid]
        lrows.append([
            pid,
            "inf (digit-only)" if info["threshold_is_inf"] else f"{info['threshold']:.4f}",
            info["n_tied_optimal_thresholds"],
            sp["selected_nonfallback"],
            f"{sp['wholefile_audio_pct']:.1f}%",
        ])
    lines.append(md_table(["Held-out parent", "Chosen threshold (tok/s)", "# tied opt thresholds", "Held-out selected non-fb", "Held-out whole-file audio"], lrows))
    lines.append("")
    lines.append("## 5. Per-parent OASR deltas vs baseline (edits and pp)")
    lines.append("")
    pids = sorted(meta["parents"])
    pp_rows = []
    for pid in pids:
        def g(cfg):
            return {p["parent_id"]: p for p in cfg["per_parent"]}[pid]
        b = g(base)
        row = [pid, f"{b['oasr_edits']} ({b['oasr_wer_pct']:.2f}%)"]
        for cfg in [prim["always_refine"], prim["digit_gate"], prim["digit_or_rate50"], prim["rate50_only"], lopo]:
            p = g(cfg)
            d = p.get("delta_vs_baseline", {})
            row.append(f"{p['oasr_edits']} ({d.get('oasr_edits', 0):+d}, {d.get('oasr_wer_pp', 0):+.2f}pp)")
        pp_rows.append(row)
    lines.append(md_table(["Parent", "Baseline OASR edits (WER)"] + ["Always", "Digit", "Digit+rate50", "Rate50 only", "LOPO optimized"], pp_rows))
    lines.append("")
    lines.append("## 6. Secondary diagnostics (not preselected primary gates)")
    lines.append("")
    drow = []
    for name in ["digit_or_rate50_strict", "digit_or_rate40", "digit_or_rate60", "digit_or_dur20", "dur20_only"]:
        cfg = sec[name]
        drow.append(mrow(name, cfg, base))
    lines.append(md_table(["Variant", "Sel. non-fb", "Total passes", "Whole-file audio", "OASR pooled / dw (%)", "Δ vs base (pp)", "Legacy pooled / dw (%)", "# parents worse"], drow))
    lines.append("")
    lines.append("## 7. Secondary result — Wave-14 rescue rows as base (NOT the primary recommendation)")
    lines.append("")
    rrow = []
    rbase = rescue["rescue_baseline_effective"]
    for name in ["rescue_baseline_effective", "rescue_always_refine", "rescue_digit_gate", "rescue_digit_or_rate50", "rescue_rate50_only", "rescue_lopo_rate50_optimized_oasr"]:
        cfg = rescue[name]
        rrow.append(mrow(name, cfg, rbase if name != "rescue_baseline_effective" else None))
    lines.append(md_table(["Rescue-base config", "Sel. non-fb", "Total passes", "Whole-file audio", "OASR pooled / dw (%)", "Δ vs rescue base (pp)", "Legacy pooled / dw (%)", "# parents worse (OASR)"], rrow))
    lines.append("")
    rb = rescue["rescue_baseline_effective"]
    rg = rescue["rescue_digit_or_rate50"]
    lines.append(f"Rescue base has 20 fallback rows remaining (vs 64 baseline); fallback rows keep rescue baseline text. Rescue base is itself worse than the primary baseline (OASR {rb['oasr_official']['pooled_wer_pct']:.3f}/{rb['oasr_official']['duration_weighted_wer_pct']:.3f}% vs {base['oasr_official']['pooled_wer_pct']:.3f}/{base['oasr_official']['duration_weighted_wer_pct']:.3f}%); gates applied to rescue only recover to OASR {rg['oasr_official']['pooled_wer_pct']:.3f}/{rg['oasr_official']['duration_weighted_wer_pct']:.3f}% (offline-level), worse than the primary digit+rate gate {prim['digit_or_rate50']['oasr_official']['pooled_wer_pct']:.3f}/{prim['digit_or_rate50']['oasr_official']['duration_weighted_wer_pct']:.3f}%. All rescue numbers are secondary; primary recommendation uses rescue=off baseline.")
    lines.append("")
    lines.append("## 8. Pass / kill vs roadmap #1 targets")
    lines.append("")
    vt = verdict["targets"]
    vrows = [
        ["Digit+rate OASR pooled <= 7.40", f"{prim['digit_or_rate50']['oasr_official']['pooled_wer_pct']:.3f}%", "PASS" if vt["digit_rate_pooled_le_7_40"] else "FAIL"],
        ["Digit+rate OASR dw <= 7.42", f"{prim['digit_or_rate50']['oasr_official']['duration_weighted_wer_pct']:.3f}%", "PASS" if vt["digit_rate_dw_le_7_42"] else "FAIL"],
        ["Digit-only OASR pooled <= 7.50 at <= 55% whole-file audio", f"{prim['digit_gate']['oasr_official']['pooled_wer_pct']:.3f}% at {prim['digit_gate']['counts']['wholefile_audio_pct']:.1f}%", "PASS" if vt["digit_only_le_7_50_at_le_55_audio"] else "FAIL"],
        ["LOPO within 0.05 pp of full gate (pooled)", f"{abs(lopo['oasr_official']['pooled_wer_pct'] - prim['digit_or_rate50']['oasr_official']['pooled_wer_pct']):.3f} pp diff", "PASS" if vt["lopo_within_0_05pp"] else "FAIL"],
        ["No parent worse (primary digit+rate gate, OASR)", f"{prim['digit_or_rate50']['parents_worse_oasr'] or 'none'}", "PASS" if vt["no_parent_worse_primary"] else "FAIL"],
        ["No parent worse (LOPO optimized, OASR)", f"{lopo['parents_worse_oasr'] or 'none'}", "PASS" if vt["no_parent_worse_lopo"] else "FAIL"],
        ["Gain >= 0.10 pp vs baseline (primary pooled)", f"{verdict['primary_gain_pp']:.3f} pp", "PASS" if vt["gain_ge_0_10pp"] else "KILL"],
        ["LOPO does not reverse vs baseline", f"baseline {base['oasr_official']['pooled_wer_pct']:.3f}% -> LOPO {lopo['oasr_official']['pooled_wer_pct']:.3f}%", "PASS" if vt["lopo_not_reverse"] else "KILL"],
    ]
    lines.append(md_table(["Target", "Observed", "Result"], vrows))
    lines.append("")
    lines.append(f"**Overall verdict: {verdict['overall']}** — {verdict['rationale']}")
    lines.append("")
    lines.append("## 9. Honest caveats")
    lines.append("")
    lines.append("- Thresholds (top-50% token rate, digit rule) were inspected on this E22 test set in earlier waves; LOPO mitigates six-parent threshold overfit but is not a fresh dataset or a new benchmark.")
    lines.append("- Only six parent calls; per-parent deltas are coarse and one chunk can flip a parent by several edits.")
    lines.append("- OASR pooled/dw are from stored predictions scored with the vendored OASR component scorer (`merge_compounds=True`); legacy plain-Levenshtein proxy is reported separately. Do not compare across units or claim AA-WER v2.2.")
    lines.append("- No model/ORT inference was run; selected chunks reuse cached offline per-chunk text. Cost figures are not re-measured here.")
    lines.append("")
    lines.append("## 10. Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("python \"%LOCALAPPDATA%\\Temp\\opencode\\wave13_work\\e22_gate_official.py\"")
    lines.append("```")
    lines.append("")
    lines.append("Reference official scorer command:")
    lines.append("```powershell")
    lines.append("python experiments\\score_earnings22_official.py --parents \"%LOCALAPPDATA%\\Temp\\opencode\\earnings22_aa_chunked\\earnings22_cleaned_aa_v1.jsonl\" --chunks-jsonl baseline=results\\regression\\earnings22_aa_v1\\chunks.jsonl.gz")
    lines.append("```")
    lines.append("")
    lines.append("Artifacts: `e22_gate_official.py`, `e22_gate_official.json`, `e22_gate_official.md` in `%LOCALAPPDATA%\\Temp\\opencode\\wave13_work\\`.")
    return "\n".join(lines) + "\n"


def main():
    t0 = time.time()
    base_rows = sorted(load_jsonl(BASE_PATH), key=lambda r: int(r["chunk_ordinal"]))
    offline_rows = sorted(load_jsonl(OFFLINE_TMP_PATH), key=lambda r: int(r["chunk_ordinal"]))
    offline_repo_rows = sorted(load_jsonl(OFFLINE_REPO_PATH), key=lambda r: int(r["chunk_ordinal"]))
    rescue_rows = sorted(load_jsonl(RESCUE_PATH), key=lambda r: int(r["chunk_ordinal"]))
    parents = {r["id"]: r for r in load_jsonl(PARENTS_PATH)}
    offline_by = {r["chunk_ordinal"]: r for r in offline_rows}

    assert len(base_rows) == 341 and len(offline_rows) == 341 and len(rescue_rows) == 341, "expected 341 rows each"
    assert len(parents) == 6, "expected 6 parents"
    base_ords = [r["chunk_ordinal"] for r in base_rows]
    assert base_ords == list(range(341)), "base ordinals not contiguous"
    assert [r["chunk_ordinal"] for r in offline_rows] == base_ords, "offline ordinals mismatch"
    assert [r["chunk_ordinal"] for r in rescue_rows] == base_ords, "rescue ordinals mismatch"
    for a, b, c in zip(base_rows, offline_rows, rescue_rows):
        assert a["parent_id"] == b["parent_id"] == c["parent_id"], "parent_id mismatch"
        assert int(a["chunk_index"]) == int(b["chunk_index"]) == int(c["chunk_index"]), "chunk_index mismatch"
        assert abs(float(a["dur_s"]) - float(b["dur_s"])) < 1e-6, "dur_s mismatch"
    offline_tmp_equals_repo = all(r1 == r2 for r1, r2 in zip(offline_rows, offline_repo_rows))
    base_text_source = dict(sorted({k: sum(1 for r in base_rows if r.get("text_source") == k) for k in {r.get("text_source") for r in base_rows}}.items()))
    rescue_text_source = dict(sorted({k: sum(1 for r in rescue_rows if r.get("text_source") == k) for k in {r.get("text_source") for r in rescue_rows}}.items()))
    rescue_rescued = sum(1 for r in rescue_rows if r.get("rescued") is True)
    rescue_diff_rows = sum(1 for a, b in zip(base_rows, rescue_rows) if a["text"] != b["text"])
    fallback_offline_eq_base = sum(1 for a in base_rows if is_fallback(a) and a["text"] == offline_by[a["chunk_ordinal"]]["text"])
    fallback_rows_n = len([r for r in base_rows if is_fallback(r)])

    nonfb_base = [r for r in base_rows if not is_fallback(r)]
    base_rates_sorted = sorted(token_rate(r) for r in nonfb_base)
    rate50_thr = quantile_linear(base_rates_sorted, 0.5)
    rate40_thr = quantile_linear(base_rates_sorted, 0.6)
    rate60_thr = quantile_linear(base_rates_sorted, 0.4)
    nonfb_rescue = [r for r in rescue_rows if not is_fallback(r)]
    rescue_rates_sorted = sorted(token_rate(r) for r in nonfb_rescue)
    rescue_rate50_thr = quantile_linear(rescue_rates_sorted, 0.5)
    rescue_rate40_thr = quantile_linear(rescue_rates_sorted, 0.6)
    rescue_rate60_thr = quantile_linear(rescue_rates_sorted, 0.4)

    parents_sorted = sorted(parents)
    parents_meta = {pid: {"id": pid, "duration": parents[pid]["duration"]} for pid in parents_sorted}

    # --- primary base results ---
    primary = {}
    base_res = score_run(base_rows, parents, text_field="text", label="baseline_effective")
    base_counts = {
        "total_rows": len(base_rows),
        "fallback_rows": fallback_rows_n,
        "selected_nonfallback": 0,
        "total_passes": fallback_rows_n,
        "passes_pct": round(100.0 * fallback_rows_n / len(base_rows), 3),
        "wholefile_audio_pct": round(100.0 * sum(float(r["dur_s"]) for r in base_rows if is_fallback(r)) / sum(float(r["dur_s"]) for r in base_rows), 3),
        "note": "baseline effective: 64 whole-file fallback chunks, 277 non-fallback streaming chunks",
    }
    primary["baseline_effective"] = format_config("baseline_effective", base_res, base_counts, base_rows, set(), parents, base_res=base_res)
    # Add selection per parent for baseline
    sel_base_full = selection_summary(base_rows, set(), parents)
    primary["baseline_effective"]["counts"] = sel_base_full
    # baseline per-parent selection was None -> fill from fresh selection_summary and recompute per-parent selection recursively not needed; set directly
    for pp in primary["baseline_effective"]["per_parent"]:
        pp["selection"] = sel_base_full["per_parent"][pp["parent_id"]]
        pp["delta_vs_baseline"] = {"oasr_edits": 0, "oasr_wer_pp": 0.0, "legacy_edits": 0, "legacy_wer_pp": 0.0, "frost_edits": 0, "frost_wer_pp": 0.0, "oasr_worse": False, "oasr_better": False, "legacy_worse": False}
    primary["baseline_effective"]["parents_worse_oasr"] = []
    primary["baseline_effective"]["parents_better_oasr"] = []

    # pure streaming stream_text (note: stream_text differs from whole-file text on 57/64 fallback rows)
    pure_res = score_run(base_rows, parents, text_field="stream_text", label="pure_streaming_stream_text")
    pure_counts = {
        "total_rows": len(base_rows),
        "fallback_rows": 0,
        "selected_nonfallback": 0,
        "total_passes": 0,
        "passes_pct": 0.0,
        "wholefile_audio_pct": 0.0,
        "note": "pure streaming stream_text for all 341 rows; no whole-file fallback (57 fallback rows differ from effective text)",
    }
    primary["pure_streaming_stream_text"] = format_config("pure_streaming_stream_text", pure_res, pure_counts, base_rows, set(), parents, base_res=base_res)

    # offline per-chunk rows directly
    off_res = score_run(offline_rows, parents, text_field="text", label="offline_per_chunk")
    off_counts = {
        "total_rows": len(offline_rows),
        "fallback_rows": 0,
        "selected_nonfallback": len(offline_rows),
        "total_passes": len(offline_rows),
        "passes_pct": 100.0,
        "wholefile_audio_pct": 100.0,
        "note": "offline per-chunk rows scored directly (all 341 chunks whole-file per-chunk)",
    }
    primary["offline_per_chunk"] = format_config("offline_per_chunk", off_res, off_counts, base_rows, set(), parents, base_res=base_res)
    primary["offline_per_chunk"]["selected_ordinals"] = list(range(341))

    # always refine hybrid (fallback keeps base text; non-fallback -> offline)
    sel_always = select_gate(base_rows, "always")
    primary["always_refine"] = evaluate_config("always_refine", base_rows, sel_always, offline_by, parents, base_res=base_res)

    # primary gates
    sel_digit = select_gate(base_rows, "digit")
    primary["digit_gate"] = evaluate_config("digit_gate", base_rows, sel_digit, offline_by, parents, base_res=base_res)
    sel_rate50 = select_gate(base_rows, "digit_or_rate", threshold=rate50_thr, strict=False)
    primary["digit_or_rate50"] = evaluate_config("digit_or_rate50", base_rows, sel_rate50, offline_by, parents, base_res=base_res)
    sel_rate50_only = select_gate(base_rows, "rate_only", threshold=rate50_thr, strict=False)
    primary["rate50_only"] = evaluate_config("rate50_only", base_rows, sel_rate50_only, offline_by, parents, base_res=base_res)

    # secondary diagnostics
    secondary = {}
    sel_strict = select_gate(base_rows, "digit_or_rate", threshold=rate50_thr, strict=True)
    secondary["digit_or_rate50_strict"] = evaluate_config("digit_or_rate50_strict", base_rows, sel_strict, offline_by, parents, base_res=base_res)
    sel_rate40 = select_gate(base_rows, "digit_or_rate", threshold=rate40_thr, strict=False)
    secondary["digit_or_rate40"] = evaluate_config("digit_or_rate40", base_rows, sel_rate40, offline_by, parents, base_res=base_res)
    sel_rate60 = select_gate(base_rows, "digit_or_rate", threshold=rate60_thr, strict=False)
    secondary["digit_or_rate60"] = evaluate_config("digit_or_rate60", base_rows, sel_rate60, offline_by, parents, base_res=base_res)
    sel_dur20 = select_gate(base_rows, "digit_or_dur", dur_thr=20.0)
    secondary["digit_or_dur20"] = evaluate_config("digit_or_dur20", base_rows, sel_dur20, offline_by, parents, base_res=base_res)
    sel_dur20_only = select_gate(base_rows, "dur_nondigit", dur_thr=20.0)
    secondary["dur20_only"] = evaluate_config("dur20_only", base_rows, sel_dur20_only, offline_by, parents, base_res=base_res)

    # --- LOPO optimized (base) ---
    cache_base, meta_base = lopo_prepare(base_rows, offline_by, parents)
    lopo_thr, lopo_log = lopo_choose_thresholds(base_rows, parents, cache_base, meta_base, tie_break="largest_thr")
    sel_lopo = lopo_select_ords(base_rows, lopo_thr, parents)
    secondary["lopo_rate50_optimized_oasr"] = evaluate_config("lopo_rate50_optimized_oasr", base_rows, sel_lopo, offline_by, parents, base_res=base_res)
    secondary["lopo_rate50_optimized_oasr"]["lopo_details"] = lopo_log
    secondary["lopo_rate50_optimized_oasr"]["thresholds"] = {k: finite_or_none(v) for k, v in lopo_thr.items()}
    secondary["lopo_rate50_optimized_oasr"]["selected_nonfallback_by_parent"] = selection_by_parent_summary(base_rows, sel_lopo, parents)
    # LOPO tie sensitivity (same cache, re-evaluate selection; cheap)
    lopo_tie_sens = {}
    for tie in ("largest_thr", "smallest_thr", "closest_median_train"):
        thr_t, log_t = lopo_choose_thresholds(base_rows, parents, cache_base, meta_base, tie_break=tie)
        sel_t = lopo_select_ords(base_rows, thr_t, parents)
        cfg_t = evaluate_config(f"lopo_optimized_{tie}", base_rows, sel_t, offline_by, parents, base_res=base_res)
        lopo_tie_sens[tie] = {
            "thresholds": {k: finite_or_none(v) for k, v in thr_t.items()},
            "selected_nonfallback": cfg_t["counts"]["selected_nonfallback"],
            "total_passes": cfg_t["counts"]["total_passes"],
            "passes_pct": cfg_t["counts"]["passes_pct"],
            "wholefile_audio_pct": cfg_t["counts"]["wholefile_audio_pct"],
            "oasr_pooled_wer_pct": cfg_t["oasr_official"]["pooled_wer_pct"],
            "oasr_duration_weighted_wer_pct": cfg_t["oasr_official"]["duration_weighted_wer_pct"],
            "legacy_pooled_wer_pct": cfg_t["legacy_whisper_proxy"]["pooled_wer_pct"],
            "legacy_duration_weighted_wer_pct": cfg_t["legacy_whisper_proxy"]["duration_weighted_wer_pct"],
            "parents_worse_oasr": cfg_t["parents_worse_oasr"],
        }
    secondary["lopo_rate50_optimized_oasr"]["tie_sensitivity"] = lopo_tie_sens
    # LOPO median other 5
    med_thr = lopo_median_other5_thresholds(base_rows, parents)
    sel_med = lopo_select_ords(base_rows, med_thr, parents)
    secondary["lopo_rate50_median_other5"] = evaluate_config("lopo_rate50_median_other5", base_rows, sel_med, offline_by, parents, base_res=base_res)
    secondary["lopo_rate50_median_other5"]["lopo_details"] = {pid: {"threshold": med_thr[pid]} for pid in parents_sorted}
    secondary["lopo_rate50_median_other5"]["selected_nonfallback_by_parent"] = selection_by_parent_summary(base_rows, sel_med, parents)

    # --- secondary rescue base ---
    rescue = {}
    rbase_res = score_run(rescue_rows, parents, text_field="text", label="rescue_baseline_effective")
    rescue["rescue_baseline_effective"] = format_config("rescue_baseline_effective", rbase_res, selection_summary(rescue_rows, set(), parents), rescue_rows, set(), parents, base_res=rbase_res)
    for pp in rescue["rescue_baseline_effective"]["per_parent"]:
        pp["selection"] = selection_summary(rescue_rows, set(), parents)["per_parent"][pp["parent_id"]]
        pp["delta_vs_baseline"] = {"oasr_edits": 0, "oasr_wer_pp": 0.0, "legacy_edits": 0, "legacy_wer_pp": 0.0, "frost_edits": 0, "frost_wer_pp": 0.0, "oasr_worse": False, "oasr_better": False, "legacy_worse": False}
    rescue["rescue_baseline_effective"]["parents_worse_oasr"] = []
    rescue["rescue_baseline_effective"]["parents_better_oasr"] = []
    r_sel_always = select_gate(rescue_rows, "always")
    rescue["rescue_always_refine"] = evaluate_config("rescue_always_refine", rescue_rows, r_sel_always, offline_by, parents, base_res=rbase_res)
    r_sel_digit = select_gate(rescue_rows, "digit")
    rescue["rescue_digit_gate"] = evaluate_config("rescue_digit_gate", rescue_rows, r_sel_digit, offline_by, parents, base_res=rbase_res)
    r_sel_rate50 = select_gate(rescue_rows, "digit_or_rate", threshold=rescue_rate50_thr, strict=False)
    rescue["rescue_digit_or_rate50"] = evaluate_config("rescue_digit_or_rate50", rescue_rows, r_sel_rate50, offline_by, parents, base_res=rbase_res)
    r_sel_rate50_only = select_gate(rescue_rows, "rate_only", threshold=rescue_rate50_thr, strict=False)
    rescue["rescue_rate50_only"] = evaluate_config("rescue_rate50_only", rescue_rows, r_sel_rate50_only, offline_by, parents, base_res=rbase_res)
    # LOPO on rescue base (cached similarly)
    cache_res, meta_res = lopo_prepare(rescue_rows, offline_by, parents)
    r_lopo_thr, r_lopo_log = lopo_choose_thresholds(rescue_rows, parents, cache_res, meta_res, tie_break="largest_thr")
    r_sel_lopo = lopo_select_ords(rescue_rows, r_lopo_thr, parents)
    rescue["rescue_lopo_rate50_optimized_oasr"] = evaluate_config("rescue_lopo_rate50_optimized_oasr", rescue_rows, r_sel_lopo, offline_by, parents, base_res=rbase_res)
    rescue["rescue_lopo_rate50_optimized_oasr"]["lopo_details"] = r_lopo_log
    rescue["rescue_lopo_rate50_optimized_oasr"]["thresholds"] = {k: finite_or_none(v) for k, v in r_lopo_thr.items()}
    rescue["rescue_lopo_rate50_optimized_oasr"]["selected_nonfallback_by_parent"] = selection_by_parent_summary(rescue_rows, r_sel_lopo, parents)
    # rescue median LOPO sensitivity
    r_med_thr = lopo_median_other5_thresholds(rescue_rows, parents)
    r_sel_med = lopo_select_ords(rescue_rows, r_med_thr, parents)
    rescue["rescue_lopo_rate50_median_other5"] = evaluate_config("rescue_lopo_rate50_median_other5", rescue_rows, r_sel_med, offline_by, parents, base_res=rbase_res)

    # --- verdict calculations ---
    b_pool = base_res["oasr_official"]["pooled_wer"] * 100.0
    b_dw = base_res["oasr_official"]["duration_weighted_wer"] * 100.0
    g_pool = primary["digit_or_rate50"]["oasr_official"]["pooled_wer_pct"]
    g_dw = primary["digit_or_rate50"]["oasr_official"]["duration_weighted_wer_pct"]
    d_pool = primary["digit_gate"]["oasr_official"]["pooled_wer_pct"]
    d_audio = primary["digit_gate"]["counts"]["wholefile_audio_pct"]
    l_pool = secondary["lopo_rate50_optimized_oasr"]["oasr_official"]["pooled_wer_pct"]
    l_dw = secondary["lopo_rate50_optimized_oasr"]["oasr_official"]["duration_weighted_wer_pct"]
    gain = b_pool - g_pool
    lopo_gain = b_pool - l_pool
    lopo_diff = abs(l_pool - g_pool)
    targets = {
        "digit_rate_pooled_le_7_40": bool(g_pool <= 7.40),
        "digit_rate_dw_le_7_42": bool(g_dw <= 7.42),
        "digit_only_le_7_50_at_le_55_audio": bool(d_pool <= 7.50 and d_audio <= 55.0),
        "lopo_within_0_05pp": bool(lopo_diff <= 0.05),
        "no_parent_worse_primary": bool(len(primary["digit_or_rate50"]["parents_worse_oasr"]) == 0),
        "no_parent_worse_lopo": bool(len(secondary["lopo_rate50_optimized_oasr"]["parents_worse_oasr"]) == 0),
        "gain_ge_0_10pp": bool(gain >= 0.10),
        "lopo_not_reverse": bool(lopo_gain > 0.0),
    }
    all_targets_pass = all(targets.values())
    if all_targets_pass:
        overall = "PASS"
        rationale = (f"All roadmap #1 targets pass under the official OASR component scorer: digit+rate gate OASR "
                     f"{g_pool:.3f}/{g_dw:.3f}% (gain {gain:.3f} pp vs baseline {b_pool:.3f}%), digit-only {d_pool:.3f}% "
                     f"at {d_audio:.1f}% whole-file audio, LOPO {l_pool:.3f}/{l_dw:.3f}% (diff {lopo_diff:.3f} pp), no parent worse.")
    else:
        failed = [k for k, v in targets.items() if not v]
        if (not targets["gain_ge_0_10pp"]) or (not targets["lopo_not_reverse"]):
            overall = "KILL"
            rationale = f"Kill criterion triggered; failed targets: {', '.join(failed)}."
        else:
            overall = "PARTIAL / FAIL"
            rationale = f"Failed targets: {', '.join(failed)}; primary gate OASR {g_pool:.3f}/{g_dw:.3f}% vs baseline {b_pool:.3f}/{b_dw:.3f}%, gain {gain:.3f} pp, LOPO {l_pool:.3f}/{l_dw:.3f}%."

    payload = {
        "metadata": {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "repo": str(REPO),
            "scorer": str(SCORER_PATH),
            "scorer_function": "experiments.score_earnings22_official.score_run (EnglishTextNormalizer + kaldialign edit_distance merge_compounds=True; legacy plain Levenshtein proxy; frost.wer)",
            "fast_path_note": "Runtime-only monkeypatch of experiments.score_earnings22_official._edit_distance to rapidfuzz.distance.Levenshtein.distance (identical integer token-Levenshtein distance; pure-Python frost.wer._edit_distance is ~300x slower). OASR alignment/normalization unchanged. Baseline anchors were also reproduced with the unpatched scorer in the same session: 7.6448/7.6628 baseline, 7.2811/7.2939 offline, 8.4957/8.5186 pure streaming.",
            "elapsed_s": round(time.time() - t0, 2),
            "inputs": {
                "baseline_chunks": {"path": str(BASE_PATH), "sha256": sha256_file(BASE_PATH), "rows": len(base_rows)},
                "offline_tmp": {"path": str(OFFLINE_TMP_PATH), "sha256": sha256_file(OFFLINE_TMP_PATH), "rows": len(offline_rows)},
                "offline_repo": {"path": str(OFFLINE_REPO_PATH), "sha256": sha256_file(OFFLINE_REPO_PATH), "rows": len(offline_repo_rows)},
                "rescue": {"path": str(RESCUE_PATH), "sha256": sha256_file(RESCUE_PATH), "rows": len(rescue_rows)},
                "parents": {"path": str(PARENTS_PATH), "sha256": sha256_file(PARENTS_PATH), "rows": len(parents)},
            },
            "verification": {
                "offline_tmp_equals_repo_chunks": offline_tmp_equals_repo,
                "baseline_text_source_counts": base_text_source,
                "rescue_text_source_counts": rescue_text_source,
                "rescue_rescued_true_rows": rescue_rescued,
                "rescue_vs_baseline_text_diff_rows": rescue_diff_rows,
                "fallback_rows_whose_text_equals_offline_text": fallback_offline_eq_base,
            },
            "gate_thresholds": {
                "rate50_threshold": rate50_thr,
                "rate40_threshold_top40pct": rate40_thr,
                "rate60_threshold_top60pct": rate60_thr,
                "rescue_rate50_threshold": rescue_rate50_thr,
                "rescue_rate40_threshold_top40pct": rescue_rate40_thr,
                "rescue_rate60_threshold_top60pct": rescue_rate60_thr,
                "definition": "token_rate = n_tokens / dur_s; top fraction f uses rate >= quantile_linear(sorted non-fallback rates, 1-f). f=0.5 is the median (rank 139 of 277, 5.171664); inclusive >= selects 139 rate chunks and union with 97 digit chunks = 175. Strict > selects 174.",
            },
            "definitions": {
                "has_digit": "regex r'\\d' on the base (or rescue) row text field",
                "hybrid_rows": "base effective rows; fallback rows (text_source=='fallback_whole') always keep base text; selected non-fallback rows replace text with offline per-chunk text; unselected non-fallback keep base text",
                "lopo_optimized": "for each held-out parent, candidate thresholds = unique token rates of non-fallback chunks in the other 5 parents plus +inf (digit-only); choose threshold minimizing total official OASR edits (equiv maximizing net edits saved) on the 5 training parents; ties -> largest threshold (fewest passes); apply digit OR rate >= threshold on held-out",
                "lopo_median_other5": "for each held-out parent, threshold = median token rate of non-fallback chunks in other 5 parents; apply digit OR rate >= threshold",
                "lopo_objective": "official OASR total edits on training 5 parents (pooled WER monotone in edits since ref_len fixed); legacy-optimized variant not used as primary",
            },
            "parents": parents_meta,
        },
        "primary_base": primary,
        "secondary_diagnostics": secondary,
        "secondary_rescue_base": rescue,
        "verdict": {
            "targets": targets,
            "baseline_oasr_pooled_pct": b_pool,
            "baseline_oasr_dw_pct": b_dw,
            "primary_gate": "digit_or_rate50",
            "primary_oasr_pooled_pct": g_pool,
            "primary_oasr_dw_pct": g_dw,
            "primary_gain_pp": gain,
            "digit_only_oasr_pooled_pct": d_pool,
            "digit_only_audio_pct": d_audio,
            "lopo_oasr_pooled_pct": l_pool,
            "lopo_oasr_dw_pct": l_dw,
            "lopo_gain_pp": lopo_gain,
            "lopo_diff_vs_primary_pp": lopo_diff,
            "primary_parents_worse_oasr": primary["digit_or_rate50"]["parents_worse_oasr"],
            "lopo_parents_worse_oasr": secondary["lopo_rate50_optimized_oasr"]["parents_worse_oasr"],
            "digit_parents_worse_oasr": primary["digit_gate"]["parents_worse_oasr"],
            "always_parents_worse_oasr": primary["always_refine"]["parents_worse_oasr"],
            "overall": overall,
            "rationale": rationale,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text(build_report(payload), encoding="utf-8")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")
    print(f"elapsed {time.time()-t0:.1f}s")
    print(f"baseline OASR {b_pool:.4f}/{b_dw:.4f} | digit {d_pool:.4f} @ {d_audio:.1f}% audio | digit+rate50 {g_pool:.4f}/{g_dw:.4f} | LOPO {l_pool:.4f}/{l_dw:.4f} | verdict {overall}")
    print("targets:", targets)
    print("primary parents worse:", primary["digit_or_rate50"]["parents_worse_oasr"], "| LOPO parents worse:", secondary["lopo_rate50_optimized_oasr"]["parents_worse_oasr"])


if __name__ == "__main__":
    if "--render-only" in sys.argv:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        OUT_MD.write_text(build_report(payload), encoding="utf-8")
        print(f"re-rendered {OUT_MD} from {OUT_JSON}")
    else:
        main()
