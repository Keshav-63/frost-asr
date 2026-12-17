#!/usr/bin/env python3
"""Analyze main_raw.json (+ quality_raw.json, smoke_raw.json) for the provisional display study."""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
OUT = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode" / "provisional_display"
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from frost.wer import corpus_wer, corpus_cer, wer, cer, normalize  # noqa: E402


def pctl(vals, q):
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 3)


def stats(vals, nd=3):
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(len(a)), "mean": round(float(a.mean()), nd), "p50": round(float(np.median(a)), nd),
            "p95": round(float(np.percentile(a, 95)), nd), "max": round(float(a.max()), nd),
            "min": round(float(a.min()), nd), "sum": round(float(a.sum()), nd)}


def lev(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def tok_rows(events, roles=("committed",), phases=None, exclude_phases=()):
    rows = []
    if isinstance(events, dict):
        events = [e for lab in events for e in events[lab]]
    for ev in events:
        if ev["role"] not in roles:
            continue
        if phases is not None and ev["phase"] not in phases:
            continue
        if ev["phase"] in exclude_phases:
            continue
        for t in ev["tokens"]:
            rows.append({
                "chunk": ev["chunk"], "phase": ev["phase"], "wall_s": ev["wall_s"],
                "audio_ready_s": ev["audio_ready_s"], "frame": t["frame"], "piece": t["piece"],
                "index": t["index"], "t_s": t["t_s"], "lag_intrinsic_s": t["lag_intrinsic_s"],
                "lag_wall_s": round(ev["wall_s"] - t["t_s"], 5),
                "wall_overhead_s": round(ev["wall_s"] - ev["audio_ready_s"], 5),
            })
    return rows


def committed_events(r, label="committed"):
    return [e for e in r["events"][label] if e["role"] == "committed"]


def prov_feed_events(r, label="prov"):
    return [e for e in r["events"][label] if e["role"] == "provisional" and e["phase"] == "feed"]


def analyze_utt(r, scenario_tag, baseline_r=None):
    events = r["events"]
    fin_c = r["finish"]["committed"]
    has_prov = "prov" in r["finish"]
    fin_p = r["finish"].get("prov")
    out = {"item_id": r["item_id"], "set": r["set"], "ref": r["ref"], "audio_s": r["audio_s"]}

    # --- transcripts ---
    out["committed_text"] = fin_c["text"]
    out["committed_wer"] = round(wer(r["ref"], fin_c["text"]), 4)
    out["committed_cer"] = round(cer(r["ref"], fin_c["text"]), 4)
    out["committed_flagged"] = fin_c["collapse_flagged"]
    out["committed_source"] = fin_c["text_source"]
    if baseline_r is not None:
        fb = baseline_r["finish"]["committed"]
        out["committed_equals_baseline"] = {
            "text": fin_c["text"] == fb["text"],
            "raw": fin_c["raw"] == fb["raw"],
            "tokens": ([(t["frame"], t["piece"]) for t in fin_c["tokens"]] ==
                       [(t["frame"], t["piece"]) for t in fb["tokens"]]),
            "chunk_grid": ([(g["chunk"], g["emitted_before"], g["emitted_after"], g["core"], g["n_tokens"]) for g in fin_c["chunk_grid"]] ==
                           [(g["chunk"], g["emitted_before"], g["emitted_after"], g["core"], g["n_tokens"]) for g in fb["chunk_grid"]]),
        }
    if has_prov:
        out["provisional_text_full"] = fin_p["provisional_text"]
        out["provisional_text_streaming_raw"] = fin_p["streaming_raw"]
        out["provisional_wer_full"] = round(wer(r["ref"], fin_p["provisional_text"]), 4)
        out["provisional_cer_full"] = round(cer(r["ref"], fin_p["provisional_text"]), 4)
        out["provisional_flagged"] = fin_p["collapse_flagged"]
        out["provisional_alert"] = fin_p["collapse_alert"]
        out["prov_vs_committed_wer"] = round(wer(fin_c["text"], fin_p["provisional_text"]), 4)
        out["prov_vs_committed_token_edits_full"] = lev(
            [t["piece"] for t in fin_p["tokens"]], [t["piece"] for t in fin_c["tokens"]])
        # frame grid match
        gc = [(g["chunk"], g["emitted_before"], g["emitted_after"], g["core"], g["pos_core"]) for g in fin_c["chunk_grid"]]
        gp = [(g["chunk"], g["emitted_before"], g["emitted_after"], g["core"], g["pos_core"]) for g in fin_p["chunk_grid"]]
        out["frame_grid_match"] = (gc == gp)
        out["chunk_count_committed"] = len(gc)
        out["chunk_count_provisional"] = len(gp)

    # --- token lag rows ---
    c_rows = tok_rows(events, roles=("committed",))
    out["committed_tokens"] = {
        "n": len(c_rows),
        "lag_wall_s": stats([x["lag_wall_s"] for x in c_rows]),
        "lag_intrinsic_s": stats([x["lag_intrinsic_s"] for x in c_rows]),
        "wall_overhead_s": stats([x["wall_overhead_s"] for x in c_rows]),
        "lag_wall_s_feed_tokens": stats([x["lag_wall_s"] for x in c_rows if x["phase"] == "feed"]),
        "lag_wall_s_finish_tokens": stats([x["lag_wall_s"] for x in c_rows if x["phase"] == "finish"]),
    }
    if has_prov:
        p_rows = tok_rows(events, roles=("provisional",), phases=("feed",))
        out["prov_tokens"] = {
            "n_feed_displayed": len(p_rows),
            "lag_wall_s": stats([x["lag_wall_s"] for x in p_rows]),
            "lag_intrinsic_s": stats([x["lag_intrinsic_s"] for x in p_rows]),
            "wall_overhead_s": stats([x["wall_overhead_s"] for x in p_rows]),
        }

    # --- first text ---
    def first_token_wall(evs):
        ts = [e["wall_s"] for e in evs if e["n_tokens"] > 0]
        return (min(ts) if ts else None)

    def first_chunk_wall(evs):
        return min((e["wall_s"] for e in evs), default=None)

    cev = committed_events(r)
    first_c_text = first_token_wall(cev)
    first_c_chunk = first_chunk_wall(cev)
    out["first_committed_text_s"] = first_c_text
    out["first_committed_chunk_s"] = first_c_chunk
    out["final_wall_s"] = fin_c["wall_after_s"]
    if not has_prov:
        out["first_visual_text_s"] = first_c_text
    if has_prov:
        pev = prov_feed_events(r)
        first_p_text = first_token_wall(pev)
        first_p_chunk = first_chunk_wall(pev)
        out["first_prov_text_s"] = first_p_text
        out["first_prov_chunk_s"] = first_p_chunk
        # earliest visible text (dim prov if any, else bright committed)
        cands = [x for x in (first_p_text, first_c_text) if x is not None]
        out["first_visual_text_s"] = min(cands) if cands else None
        out["first_visual_is_provisional"] = bool(first_p_text is not None and (first_c_text is None or first_p_text <= first_c_text))
        out["prov_text_shown_before_final"] = bool(first_p_text is not None)

    # --- reconciliation / corrections (dual only) ---
    if has_prov:
        # timeline: feed events by wall (committed first on ties), then committed finish chunks in chunk order
        feed = []
        for lab in events:
            for ev in events[lab]:
                if ev["phase"] == "feed":
                    feed.append((ev["wall_s"], 0 if ev["role"] == "committed" else 1, ev["chunk"], ev))
        feed.sort(key=lambda z: (z[0], z[1], z[2]))
        cf = sorted([e for e in cev if e["phase"] == "finish"], key=lambda e: e["chunk"])
        timeline = [(z[0], z[1], z[2], z[3]) for z in feed] + [(e["wall_s"], 0, e["chunk"], e) for e in cf]

        committed_after = 0
        committed_toks = []
        dim_tokens = []  # dicts with frame, piece, chunk(prov chunk that emitted), wall_display
        prov_chunk_wall = {}
        prov_chunk_tokens = {}
        for e in prov_feed_events(r):
            prov_chunk_wall[e["chunk"]] = e["wall_s"]
            prov_chunk_tokens[e["chunk"]] = [t["piece"] for t in e["tokens"]]
        commit_wall_by_chunk = {}
        commit_counts = Counter()
        chunk_log = []
        token_edits_at_commit = 0
        prov_tokens_replaced = 0
        prov_tokens_ignored_stale = 0
        inv_violations = 0
        dim_lifespans = []
        visible_word_edits = 0
        visible_changed_commits = 0
        visible_unchanged_commits = 0
        visible_ed_list = []

        def _vis_words(comm_list, dim_list):
            s = "".join(t["piece"] for t in comm_list) + "".join(
                t["piece"] for t in sorted(dim_list, key=lambda z: (z["frame"], z["index"])))
            return normalize(s).split()

        commit_events_processed = []
        for wall, ordr, chidx, ev in timeline:
            if ev["role"] == "committed":
                before = list(dim_tokens)
                before_words = _vis_words(committed_toks, before)
                commit_start = int(ev["emitted_before"])
                commit_end = int(ev["emitted_after"])
                # sanity: commit chunks should be contiguous
                if commit_start != committed_after:
                    inv_violations += 1
                in_range = [t for t in before if commit_start <= t["frame"] < commit_end]
                in_range.sort(key=lambda t: (t["frame"], t["index"]))
                beyond = [t for t in before if t["frame"] >= commit_end]
                comp_seg = [t["piece"] for t in ev["tokens"]]
                prov_seg = [t["piece"] for t in in_range]
                arrived = (ev["chunk"] in prov_chunk_wall and prov_chunk_wall[ev["chunk"]] < wall - 1e-9) or (
                    ev["chunk"] in prov_chunk_wall and ev["phase"] == "finish")
                # provisional chunk c was emitted at an earlier tick in every normal case; finish chunk is emitted before final
                if prov_seg == comp_seg:
                    cls = "clean_blank" if not comp_seg else "clean_confirmed"
                elif not prov_seg and comp_seg:
                    cls = "missing" if ev["chunk"] in prov_chunk_wall else "not_ready"
                elif prov_seg and not comp_seg:
                    cls = "extra_removed"
                else:
                    cls = "corrected"
                ed = lev(prov_seg, comp_seg)
                token_edits_at_commit += ed
                prov_tokens_replaced += len(in_range)
                commit_counts[cls] += 1
                if comp_seg:
                    commit_counts["comp_nonempty"] += 1
                    if cls in ("clean_confirmed",):
                        commit_counts["comp_nonempty_confirmed"] += 1
                    elif cls in ("missing", "not_ready"):
                        commit_counts["comp_nonempty_missing"] += 1
                    else:
                        commit_counts["comp_nonempty_wrong"] += 1
                if cls not in ("clean_confirmed", "clean_blank"):
                    commit_counts["any_mismatch"] += 1
                # dim lifespans for tokens in_range / replaced
                for t in in_range:
                    dim_lifespans.append(round(wall - t["wall_display"], 5))
                # drop old dim tokens by frame, keep rest
                dim_tokens = beyond
                if any(t["frame"] < commit_end for t in dim_tokens):
                    inv_violations += 1
                committed_after = commit_end
                commit_wall_by_chunk[ev["chunk"]] = wall
                committed_toks.extend(ev["tokens"])
                after_words = _vis_words(committed_toks, dim_tokens)
                vis_ed = lev(before_words, after_words)
                visible_word_edits += vis_ed
                visible_ed_list.append(vis_ed)
                if vis_ed > 0:
                    visible_changed_commits += 1
                else:
                    visible_unchanged_commits += 1
                commit_events_processed.append({
                    "wall_s": round(wall, 5), "chunk": ev["chunk"], "phase": ev["phase"],
                    "committed_frames": [commit_start, commit_end], "n_committed_tokens": len(comp_seg),
                    "n_prov_tokens_replaced": len(prov_seg), "class": cls, "token_edit_distance": ed,
                    "visible_line_word_edits": vis_ed,
                    "committed_text": "".join(comp_seg).replace("\u2581", " ").strip(),
                    "dim_text_replaced": "".join(prov_seg).replace("\u2581", " ").strip(),
                    "dim_tokens_kept_after": len(dim_tokens),
                    "dim_frames_kept_after": ([min(t["frame"] for t in dim_tokens), max(t["frame"] for t in dim_tokens)]
                                              if dim_tokens else None),
                })
            else:  # provisional feed update
                stale = [t for t in ev["tokens"] if t["frame"] < committed_after]
                prov_tokens_ignored_stale += len(stale)
                for t in ev["tokens"]:
                    if t["frame"] >= committed_after:
                        dim_tokens.append({"frame": t["frame"], "index": t["index"], "piece": t["piece"],
                                           "chunk": ev["chunk"], "wall_display": wall})
                if any(t["frame"] < committed_after for t in dim_tokens):
                    inv_violations += 1

        # any dim tokens still visible at final are cleared (never committed before final)
        final_after = fin_c["chunk_grid"][-1]["emitted_after"] if fin_c["chunk_grid"] else 0
        dim_cleared_at_final = list(dim_tokens)
        for t in dim_cleared_at_final:
            dim_lifespans.append(round(fin_c["wall_after_s"] - t["wall_display"], 5))
        committed_after_end = committed_after
        # dim lifespans all prov feed tokens (in_range or cleared at final)
        out["reconciliation"] = {
            "counts": dict(commit_counts),
            "commits_total": int(len(cf) + len([e for e in prov_feed_events(r)]) * 0),  # placeholder replaced below
            "committed_chunks_total": int(len(cev)),
            "committed_after_end": int(committed_after_end),
            "final_expected_frames": int(final_after),
            "dim_tokens_cleared_at_final": len(dim_cleared_at_final),
            "dim_frames_cleared_at_final": ([min(t["frame"] for t in dim_cleared_at_final),
                                            max(t["frame"] for t in dim_cleared_at_final)] if dim_cleared_at_final else None),
            "prov_tokens_displayed_feed": len(tok_rows(events, roles=("provisional",), phases=("feed",))),
            "prov_tokens_replaced_at_commits": int(prov_tokens_replaced),
            "prov_tokens_ignored_stale": int(prov_tokens_ignored_stale),
            "token_edits_at_commit": int(token_edits_at_commit),
            "committed_streaming_tokens": len(committed_toks),
            "edit_rate_per_committed_token": round(token_edits_at_commit / max(1, len(committed_toks)), 4),
            "dim_lifespan_s": stats(dim_lifespans),
            "invariant_violations": int(inv_violations),
            "visible_line_word_edits": int(visible_word_edits),
            "visible_line_changed_commits": int(visible_changed_commits),
            "visible_line_unchanged_commits": int(visible_unchanged_commits),
            "visible_line_word_edits_max": int(max(visible_ed_list) if visible_ed_list else 0),
            "visible_line_word_edits_by_commit": visible_ed_list,
            "commits": commit_events_processed,
        }
        out["reconciliation"]["commits_total"] = len(commit_events_processed)

    # --- timing / RTF ---
    timing = {"audio_s": r["audio_s"], "wall_end_s": r["wall_end_s"], "max_backlog_s": r["max_backlog_s"]}
    labels = list(events.keys())
    tick_tot = r["tick_totals"]
    chunk_enc = {}
    chunk_proc = {}
    for lab in labels:
        live = [e for e in events[lab] if e["phase"] != "finish_after_final"]
        enc_s = sum(e["enc_s"] for e in live)
        dec_s = sum(e["dec_s"] for e in live)
        chunk_enc[lab] = [e["enc_ms"] for e in live]
        chunk_proc[lab] = [e["proc_ms"] for e in live]
        timing[lab] = {
            "live_enc_s": round(enc_s, 4), "live_dec_s": round(dec_s, 4),
            "enc_rtf": round(enc_s / r["audio_s"], 4),
            "e2e_rtf": round((enc_s + dec_s) / r["audio_s"], 4),
            "n_chunks_live": len(live),
            "chunk_enc_ms": stats(chunk_enc[lab], 2),
            "chunk_proc_ms": stats(chunk_proc[lab], 2),
            "feed_ms_sum": round(tick_tot[lab]["feed_ms_sum"], 2),
            "nonchunk_feed_ms_sum": round(tick_tot[lab]["nonchunk_tick_feed_ms_sum"], 2),
            "nonchunk_max_feed_ms": round(tick_tot[lab]["max_nonchunk_feed_ms"], 3),
            "chunk_tick_feed_ms_sum": round(tick_tot[lab]["chunk_tick_feed_ms_sum"], 2),
            "max_chunk_tick_feed_ms": round(tick_tot[lab]["max_chunk_tick_feed_ms"], 2),
            "finish_ms": r["finish"][lab]["finish_ms"],
        }
        if has_prov and lab == "prov":
            fa = [e for e in events[lab] if e["phase"] == "finish_after_final"]
            timing[lab]["finish_after_final_enc_s"] = round(sum(e["enc_s"] for e in fa), 4)
            timing[lab]["finish_after_final_n_chunks"] = len(fa)
            timing[lab]["finish_after_final_enc_ms"] = stats([e["enc_ms"] for e in fa], 2)
    total_enc_s = sum(timing[lab]["live_enc_s"] for lab in labels)
    total_dec_s = sum(timing[lab]["live_dec_s"] for lab in labels)
    timing["total_live_enc_s"] = round(total_enc_s, 4)
    timing["total_live_dec_s"] = round(total_dec_s, 4)
    timing["total_enc_rtf"] = round(total_enc_s / r["audio_s"], 4)
    timing["total_e2e_rtf"] = round((total_enc_s + total_dec_s) / r["audio_s"], 4)
    # worker busy: all feed ticks + committed finish (provisional finish skipped live)
    busy_ms = sum(tick_tot[lab]["feed_ms_sum"] for lab in labels) + r["finish"]["committed"]["finish_ms"]
    timing["worker_busy_ms"] = round(busy_ms, 2)
    timing["worker_busy_rtf"] = round(busy_ms / 1000.0 / r["audio_s"], 4)
    # combined boundary tick stats (sum over streams on ticks with chunks)
    comb_feed = []
    comb_enc = []
    comb_proc = []
    overflow = []
    ev_by_tick = defaultdict(list)
    for lab in labels:
        for e in events[lab]:
            if e["phase"] == "feed":
                ev_by_tick[(lab, e["tick"])].append(e)
    tick_comb = []
    for tr in r["ticks_with_chunks"]:
        k = tr["tick"]
        feed_ms = sum(s["feed_ms"] for s in tr["streams"])
        enc_ms = sum(e["enc_ms"] for lab in labels for e in ev_by_tick.get((lab, k), []))
        proc_ms = sum(e["proc_ms"] for lab in labels for e in ev_by_tick.get((lab, k), []))
        comb_feed.append(feed_ms)
        comb_enc.append(enc_ms)
        comb_proc.append(proc_ms)
        rec = {"tick": k, "target_s": tr["target_s"], "feed_ms": round(feed_ms, 2),
               "chunk_enc_ms": round(enc_ms, 2), "chunk_proc_ms": round(proc_ms, 2),
               "backlog_s": tr["backlog_s"],
               "streams": {s["label"]: {"feed_ms": s["feed_ms"], "n_chunks": s["n_chunks"],
                                        "chunk_ids": s["chunk_ids"], "wall_after_s": s["wall_after_s"]}
                           for s in tr["streams"]}}
        tick_comb.append(rec)
        if feed_ms > 1280.0:
            overflow.append(rec)
    timing["combined_tick_feed_ms"] = stats(comb_feed, 2)
    timing["combined_tick_chunk_enc_ms"] = stats(comb_enc, 2)
    timing["combined_tick_chunk_proc_ms"] = stats(comb_proc, 2)
    nb = [x for x in comb_feed if x <= 1280.0]
    timing["combined_tick_feed_ms_excl_gt1280"] = stats(nb, 2)
    timing["ticks_with_chunks"] = len(comb_feed)
    timing["ticks_over_1280ms"] = len(overflow)
    timing["overflow_ticks"] = overflow[:5]
    out["timing"] = timing
    out["tick_comb"] = tick_comb  # compact for later inspection (all scenarios; modest size)
    return out


def analyze_main():
    raw = json.loads((OUT / "main_raw.json").read_text(encoding="utf-8"))
    res = {"scenarios": {}, "per_utt": {}}
    baseline_items = raw["scenarios"]["baseline"]
    for tag, items in raw["scenarios"].items():
        utts = []
        for iid, r in items.items():
            br = baseline_items[iid] if tag != "baseline" else None
            a = analyze_utt(r, tag, baseline_r=br)
            utts.append(a)
            res["per_utt"].setdefault(tag, {})[iid] = a
        # aggregate corpus WER/CER by set
        refs = [u["ref"] for u in utts]
        hyd = [u["committed_text"] for u in utts]
        agg = {
            "n_utts": len(utts),
            "audio_s": round(sum(u["audio_s"] for u in utts), 2),
            "committed_wer_corpus": round(corpus_wer(refs, hyd), 4),
            "committed_cer_corpus": round(corpus_cer(refs, hyd), 4),
        }
        # per-set corpus WER
        for sname in ("test-clean", "test-other", "tv"):
            sub = [u for u in utts if (u["set"] == sname or (sname == "tv" and u["set"] == "tv"))]
            if sub:
                agg[f"committed_wer_{sname}"] = round(corpus_wer([u["ref"] for u in sub], [u["committed_text"] for u in sub]), 4)
                agg[f"n_{sname}"] = len(sub)
        if tag == "baseline":
            fc = [u["first_committed_text_s"] for u in utts if u.get("first_committed_text_s") is not None]
            agg["first_visual_text_s"] = stats(fc, 3)
            agg["first_committed_text_s"] = stats(fc, 3)
        else:
            ft = [u["first_visual_text_s"] for u in utts if u.get("first_visual_text_s") is not None]
            agg["first_visual_text_s"] = stats(ft, 3)
            fp = [u["first_prov_text_s"] for u in utts if u.get("first_prov_text_s") is not None]
            agg["first_prov_text_s"] = stats(fp, 3)
            agg["n_utts_with_prov_text"] = len(fp)
            fc = [u["first_committed_text_s"] for u in utts if u.get("first_committed_text_s") is not None]
            agg["first_committed_text_s"] = stats(fc, 3)
        # pooled token lags
        c_lags, p_lags, c_int, p_int, c_ov, p_ov = [], [], [], [], [], []
        for iid, r in items.items():
            for x in tok_rows(r["events"], roles=("committed",)):
                c_lags.append(x["lag_wall_s"]); c_int.append(x["lag_intrinsic_s"]); c_ov.append(x["wall_overhead_s"])
            if "prov" in r["finish"]:
                for x in tok_rows(r["events"], roles=("provisional",), phases=("feed",)):
                    p_lags.append(x["lag_wall_s"]); p_int.append(x["lag_intrinsic_s"]); p_ov.append(x["wall_overhead_s"])
        agg["committed_lag_wall_s_pooled"] = stats(c_lags)
        agg["committed_lag_intrinsic_s_pooled"] = stats(c_int)
        agg["committed_wall_overhead_s_pooled"] = stats(c_ov)
        if tag != "baseline":
            agg["prov_visual_lag_wall_s_pooled"] = stats(p_lags)
            agg["prov_lag_intrinsic_s_pooled"] = stats(p_int)
            agg["prov_wall_overhead_s_pooled"] = stats(p_ov)
            agg["prov_visual_tokens_n"] = len(p_lags)
            agg["prov_visual_lag_by_utt_p50"] = [u["prov_tokens"]["lag_wall_s"].get("p50") for u in utts]
            agg["prov_visual_lag_by_utt_p95"] = [u["prov_tokens"]["lag_wall_s"].get("p95") for u in utts]
            # provisional WER corpus
            ptexts = [u["provisional_text_full"] for u in utts]
            agg["provisional_wer_corpus"] = round(corpus_wer(refs, ptexts), 4)
            agg["provisional_cer_corpus"] = round(corpus_cer(refs, ptexts), 4)
            for sname in ("test-clean", "test-other", "tv"):
                sub = [u for u in utts if u["set"] == sname]
                if sub:
                    agg[f"provisional_wer_{sname}"] = round(corpus_wer([u["ref"] for u in sub],
                                                                         [u["provisional_text_full"] for u in sub]), 4)
            # reconciliation aggregate
            cnt = Counter()
            edits = 0
            tok_comm = 0
            viol = 0
            cleared = 0
            for u in utts:
                rec = u["reconciliation"]
                c = rec["counts"]
                cnt.update({k: v for k, v in c.items()})
                edits += rec["token_edits_at_commit"]
                tok_comm += rec["committed_streaming_tokens"]
                cleared += rec["dim_tokens_cleared_at_final"]
                viol += rec["invariant_violations"]
            all_life = []
            for iid, r in items.items():
                prov_feed = {e["chunk"]: e["wall_s"] for e in prov_feed_events(r)}
                commit_wall = {e["chunk"]: e["wall_s"] for e in committed_events(r)}
                for e in prov_feed_events(r):
                    for t in e["tokens"]:
                        cidx = t["frame"] // 16
                        if cidx in commit_wall:
                            all_life.append(round(commit_wall[cidx] - e["wall_s"], 5))
                        else:
                            all_life.append(round(r["finish"]["committed"]["wall_after_s"] - e["wall_s"], 5))
            agg["reconciliation_counts"] = dict(cnt)
            agg["reconciliation_token_edits_at_commit"] = int(edits)
            agg["reconciliation_committed_streaming_tokens"] = int(tok_comm)
            agg["reconciliation_edit_rate_per_committed_token"] = round(edits / max(1, tok_comm), 4)
            agg["reconciliation_dim_tokens_cleared_at_final"] = int(cleared)
            agg["reconciliation_invariant_violations"] = int(viol)
            agg["dim_lifespan_s_pooled"] = stats(all_life)
            agg["visible_line_word_edits"] = int(sum(u["reconciliation"]["visible_line_word_edits"] for u in utts))
            agg["visible_line_changed_commits"] = int(sum(u["reconciliation"]["visible_line_changed_commits"] for u in utts))
            agg["visible_line_unchanged_commits"] = int(sum(u["reconciliation"]["visible_line_unchanged_commits"] for u in utts))
            agg["visible_line_commits_total"] = agg["visible_line_changed_commits"] + agg["visible_line_unchanged_commits"]
            agg["visible_line_changed_pct"] = round(100.0 * agg["visible_line_changed_commits"] / max(1, agg["visible_line_commits_total"]), 1)
            agg["committed_equals_baseline_all"] = all(
                all(u.get("committed_equals_baseline", {}).values()) for u in utts)
            agg["frame_grid_match_all"] = all(u.get("frame_grid_match", False) for u in utts)
        # timing aggregate
        tot_audio = sum(u["audio_s"] for u in utts)
        enc_rtfs = {lab: round(sum(u["timing"][lab]["live_enc_s"] for u in utts) / tot_audio, 4) for lab in ("committed", "prov") if lab in utts[0]["timing"]}
        agg["enc_rtf_by_label"] = enc_rtfs
        agg["enc_rtf_total"] = round(sum(v for v in enc_rtfs.values()), 4)
        agg["e2e_rtf_total"] = round(sum(sum(u["timing"][lab]["live_dec_s"] for u in utts) for lab in enc_rtfs) / tot_audio + agg["enc_rtf_total"], 4)
        agg["worker_busy_rtf"] = round(sum(u["timing"]["worker_busy_ms"] for u in utts) / 1000.0 / tot_audio, 4)
        # collect raw chunk ms from raw events
        all_enc = {"committed": []}
        if "prov" in utts[0]["timing"]:
            all_enc["prov"] = []
        for iid, r in items.items():
            for lab in all_enc:
                for e in r["events"][lab]:
                    if e["phase"] != "finish_after_final":
                        all_enc[lab].append(e["enc_ms"])
        for lab, vals in all_enc.items():
            agg[f"chunk_enc_ms_{lab}"] = stats(vals, 1)
        # combined tick pooled
        comb_feed = []
        for u in utts:
            for t in u["tick_comb"]:
                comb_feed.append(t["feed_ms"])
        agg["combined_tick_feed_ms"] = stats(comb_feed, 1)
        agg["combined_tick_feed_ms_excl_gt1280"] = stats([x for x in comb_feed if x <= 1280.0], 1)
        agg["ticks_with_chunks"] = len(comb_feed)
        agg["ticks_over_1280ms"] = int(sum(1 for x in comb_feed if x > 1280.0))
        agg["max_backlog_s"] = max(u["timing"]["max_backlog_s"] for u in utts)
        agg["wall_end_minus_audio_s"] = round(sum(u["timing"]["wall_end_s"] - u["audio_s"] for u in utts), 2)
        agg["tts_like_prov_placeholder"] = None
        res["scenarios"][tag] = {"summary": agg, "utts": utts}
    return res


def analyze_quality():
    p = OUT / "quality_raw.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {"main": {}, "extra_long": {}}
    for cfgname, rows in raw["main"].items():
        refs = [r["ref"] for r in rows]
        # effective text = committed U24 final or provisional streaming text for display configs (use streaming for all to compare like-for-like)
        stream_hyps = [r["text_streaming"] for r in rows]
        eff_hyps = [r["text_effective"] for r in rows]
        entry = {
            "n": len(rows),
            "audio_s": round(sum(r["audio_s"] for r in rows), 2),
            "streaming_wer_corpus": round(corpus_wer(refs, stream_hyps), 4),
            "streaming_cer_corpus": round(corpus_cer(refs, stream_hyps), 4),
            "effective_wer_corpus": round(corpus_wer(refs, eff_hyps), 4),
            "effective_cer_corpus": round(corpus_cer(refs, eff_hyps), 4),
            "enc_rtf": round(sum(r["enc_s"] for r in rows) / sum(r["audio_s"] for r in rows), 4),
            "e2e_rtf": round(sum(r["enc_s"] + r["dec_s"] for r in rows) / sum(r["audio_s"] for r in rows), 4),
            "chunk_ms_all": stats([v for r in rows for v in r["chunk_ms"]], 1),
            "flagged_n": int(sum(1 for r in rows if r["collapse_flagged"])),
            "alerts": [{"item_id": r["item_id"], "reason": (r["collapse_alert"] or {}).get("reason"),
                        "chunk": (r["collapse_alert"] or {}).get("chunk")} for r in rows if r["collapse_flagged"]],
            "empty_streaming_text_n": int(sum(1 for r in rows if not r["text_streaming"].strip())),
            "per_utt": [],
        }
        for sname in ("test-clean", "test-other", "tv"):
            sub = [r for r in rows if r["set"] == sname]
            if sub:
                entry[f"streaming_wer_{sname}"] = round(corpus_wer([r["ref"] for r in sub], [r["text_streaming"] for r in sub]), 4)
                entry[f"n_{sname}"] = len(sub)
        for r in rows:
            d = r["detector"]
            entry["per_utt"].append({
                "item_id": r["item_id"], "set": r["set"], "dur_s": r["audio_s"], "ref": r["ref"],
                "wer": round(wer(r["ref"], r["text_streaming"]), 4),
                "cer": round(cer(r["ref"], r["text_streaming"]), 4),
                "text_streaming": r["text_streaming"], "text_effective": r["text_effective"],
                "text_source": r["text_source"], "collapse_flagged": r["collapse_flagged"],
                "collapse_alert": r["collapse_alert"],
                "n_tokens": r["n_tokens"], "n_chunks": d["n_chunks"],
                "n_zero_speech_chunks": d["n_zero_speech_chunks"], "max_zero_speech_run": d["max_zero_speech_run"],
                "speech_sec": d["speech_sec"],
                "tokens_per_speech_s": round(r["n_tokens"] / d["speech_sec"], 3) if d["speech_sec"] > 0 else None,
                "chunk_token_counts": d["chunk_token_counts"],
                "chunk_ms_mean": r["chunk_ms_mean"], "chunk_ms_p95": r["chunk_ms_p95"], "chunk_ms_max": r["chunk_ms_max"],
                "enc_rtf": r["enc_rtf"], "fallback_elapsed_s": r["fallback_elapsed_s"],
                "fallback_stats": r["fallback_stats"],
            })
        out["main"][cfgname] = entry
    for cfgname, rows in raw.get("extra_long", {}).items():
        entry = {"per_utt": []}
        for r in rows:
            d = r["detector"]
            entry["per_utt"].append({
                "item_id": r["item_id"], "set": r["set"], "dur_s": r["audio_s"], "wer": round(wer(r["ref"], r["text_streaming"]), 4),
                "text_streaming": r["text_streaming"], "collapse_flagged": r["collapse_flagged"],
                "collapse_alert": r["collapse_alert"], "n_tokens": r["n_tokens"], "n_chunks": d["n_chunks"],
                "n_zero_speech_chunks": d["n_zero_speech_chunks"], "max_zero_speech_run": d["max_zero_speech_run"],
                "speech_sec": d["speech_sec"],
                "tokens_per_speech_s": round(r["n_tokens"] / d["speech_sec"], 3) if d["speech_sec"] > 0 else None,
                "chunk_token_counts": d["chunk_token_counts"], "text_effective": r["text_effective"],
            })
        entry["flagged_n"] = sum(1 for r in rows if r["collapse_flagged"])
        entry["alerts"] = [{"item_id": r["item_id"], "alert": r["collapse_alert"]} for r in rows if r["collapse_flagged"]]
        out["extra_long"][cfgname] = entry
    return out


def main():
    main_res = analyze_main()
    qual = analyze_quality()
    summary = {"main": main_res, "quality": qual}
    (OUT / "analysis_main.json").write_text(json.dumps(main_res, indent=1, ensure_ascii=False), encoding="utf-8")
    if qual is not None:
        (OUT / "analysis_quality.json").write_text(json.dumps(qual, indent=1, ensure_ascii=False), encoding="utf-8")
    print("=== MAIN SCENARIO SUMMARIES ===")
    for tag, sc in main_res["scenarios"].items():
        s = sc["summary"]
        print(f"\n--- {tag} ---")
        print("  committed WER/CER:", s["committed_wer_corpus"], s["committed_cer_corpus"],
              " by set:", {k: s.get(k) for k in ("committed_wer_test-clean", "committed_wer_test-other", "committed_wer_tv")})
        print("  first_visual_text_s:", s.get("first_visual_text_s"), " first_prov_text_s:", s.get("first_prov_text_s"),
              " first_committed_text_s:", s.get("first_committed_text_s"), " n_prov_text:", s.get("n_utts_with_prov_text"))
        print("  committed lag wall pooled:", s.get("committed_lag_wall_s_pooled"), " intrinsic:", s.get("committed_lag_intrinsic_s_pooled"))
        if tag != "baseline":
            print("  prov visual lag wall pooled:", s.get("prov_visual_lag_wall_s_pooled"), " intrinsic:", s.get("prov_lag_intrinsic_s_pooled"))
            print("  provisional WER/CER:", s.get("provisional_wer_corpus"), s.get("provisional_cer_corpus"),
                  " by set:", {k: s.get(k) for k in ("provisional_wer_test-clean", "provisional_wer_test-other", "provisional_wer_tv")})
            print("  committed==baseline:", s.get("committed_equals_baseline_all"), " grid match:", s.get("frame_grid_match_all"))
            print("  reconciliation counts:", s.get("reconciliation_counts"), " edits:", s.get("reconciliation_token_edits_at_commit"),
                  "/", s.get("reconciliation_committed_streaming_tokens"), " rate:", s.get("reconciliation_edit_rate_per_committed_token"))
            print("  dim cleared at final:", s.get("reconciliation_dim_tokens_cleared_at_final"), " violations:", s.get("reconciliation_invariant_violations"),
                  " dim_lifespan:", s.get("dim_lifespan_s_pooled"))
            print("  visible-line word edits/commit:", s.get("visible_line_word_edits"), "changed:",
                  s.get("visible_line_changed_commits"), "/", s.get("visible_line_commits_total"),
                  f"({s.get('visible_line_changed_pct')}%)")
        print("  enc_rtf:", s["enc_rtf_by_label"], " total:", s["enc_rtf_total"], " worker_busy_rtf:", s["worker_busy_rtf"])
        for lab in s["enc_rtf_by_label"]:
            print(f"  chunk enc ms {lab}:", s[f"chunk_enc_ms_{lab}"])
        print("  combined tick feed ms:", s["combined_tick_feed_ms"], " >1280ms:", s["ticks_over_1280ms"], "/", s["ticks_with_chunks"],
              " excl:", s["combined_tick_feed_ms_excl_gt1280"], " max_backlog:", s["max_backlog_s"])
    print("\n=== PER-UTTERANCE FIRST TEXT / LAGS ===")
    for tag in main_res["scenarios"]:
        print(f"--- {tag} ---")
        for iid, u in main_res["per_utt"][tag].items():
            print(f"  {iid:20s} dur={u['audio_s']:.2f} first_comm={u['first_committed_text_s']} first_prov={u.get('first_prov_text_s')} "
                  f"first_vis={u.get('first_visual_text_s')} comm_lag={u['committed_tokens']['lag_wall_s']} "
                  f"prov_lag={(u.get('prov_tokens') or {}).get('lag_wall_s')} provWER={u.get('provisional_wer_full')} commWER={u['committed_wer']}")
    if qual is not None:
        print("\n=== QUALITY (UNPACED) MAIN ===")
        for cfg, e in qual["main"].items():
            print(f"--- {cfg} ---")
            print("  streaming WER/CER:", e["streaming_wer_corpus"], e["streaming_cer_corpus"],
                  " effective:", e["effective_wer_corpus"], e["effective_cer_corpus"],
                  " by set:", {k: e.get(k) for k in ("streaming_wer_test-clean", "streaming_wer_test-other", "streaming_wer_tv")})
            print("  enc_rtf:", e["enc_rtf"], " e2e:", e["e2e_rtf"], " chunks ms:", e["chunk_ms_all"],
                  " flagged:", e["flagged_n"], e["alerts"], " empty_text:", e["empty_streaming_text_n"])
            for u in e["per_utt"]:
                print(f"    {u['item_id']:20s} dur={u['dur_s']:.2f} wer={u['wer']:.3f} tok={u['n_tokens']} chunks={u['n_chunks']} "
                      f"zero_speech={u['n_zero_speech_chunks']} max_run={u['max_zero_speech_run']} toks/speech_s={u['tokens_per_speech_s']} "
                      f"flag={u['collapse_flagged']} alert={(u['collapse_alert'] or {}).get('reason')} text={u['text_streaming'][:70]!r}")
        print("\n=== QUALITY EXTRA LONG ===")
        for cfg, e in qual["extra_long"].items():
            print(f"--- {cfg} flagged={e['flagged_n']} alerts={e['alerts']} ---")
            for u in e["per_utt"]:
                print(f"    {u['item_id']:20s} dur={u['dur_s']:.2f} wer={u['wer']:.3f} tok={u['n_tokens']} chunks={u['n_chunks']} "
                      f"zero_speech={u['n_zero_speech_chunks']} max_run={u['max_zero_speech_run']} toks/speech_s={u['tokens_per_speech_s']} "
                      f"flag={u['collapse_flagged']} alert={(u['collapse_alert'] or {}).get('reason')} text={u['text_streaming'][:60]!r}")


if __name__ == "__main__":
    main()
