#!/usr/bin/env python3
"""Emit compact provisional_display_summary.json from the raw/analysis artifacts."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
OUT = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode" / "provisional_display"
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from frost.wer import corpus_wer, corpus_cer, normalize  # noqa: E402

main_an = json.loads((OUT / "analysis_main.json").read_text(encoding="utf-8"))
main_raw = json.loads((OUT / "main_raw.json").read_text(encoding="utf-8"))
qual_raw = json.loads((OUT / "quality_raw.json").read_text(encoding="utf-8"))
qual_an = json.loads((OUT / "analysis_quality.json").read_text(encoding="utf-8"))
smoke = json.loads((OUT / "smoke_raw.json").read_text(encoding="utf-8"))

def clean_timing(tag):
    items = main_raw["scenarios"][tag]
    audio = sum(r["audio_s"] for r in items.values())
    res = {}
    for lab in (["committed"] if tag == "baseline" else ["committed", "prov"]):
        ms = []; enc = 0.0; dec = 0.0; spikes = []
        for r in items.values():
            for e in r["events"][lab]:
                if e["phase"] != "finish_after_final":
                    ms.append(e["enc_ms"]); enc += e["enc_s"]; dec += e["dec_s"]
                    if e["enc_ms"] > 600: spikes.append(e["enc_ms"])
        arr = np.asarray(ms); clean = arr[arr <= 600.0]; med = float(np.median(clean)) if len(clean) else 0.0
        est = enc - sum((s - med) / 1000.0 for s in spikes)
        res[lab] = {
            "raw_enc_rtf": round(enc / audio, 4), "raw_e2e_rtf": round((enc + dec) / audio, 4),
            "normal_est_enc_rtf": round(est / audio, 4),
            "chunk_ms_raw": {"n": len(arr), "mean": round(float(arr.mean()), 1), "p50": round(float(np.median(arr)), 1),
                             "p95": round(float(np.percentile(arr, 95)), 1), "max": round(float(arr.max()), 1)},
            "chunk_ms_excl_gt600": {"n": len(clean), "mean": round(float(clean.mean()), 1), "p50": round(float(np.median(clean)), 1),
                                    "p95": round(float(np.percentile(clean, 95)), 1), "max": round(float(clean.max()), 1)},
            "spikes_ms": [round(s, 1) for s in spikes],
        }
    comb = []
    for r in items.values():
        for tr in r["ticks_with_chunks"]:
            comb.append(sum(s["feed_ms"] for s in tr["streams"]))
    arr = np.asarray(comb); clean = arr[arr <= 1280.0]
    res["combined_boundary_tick_ms"] = {
        "n": len(arr), "mean": round(float(arr.mean()), 1), "p50": round(float(np.median(arr)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1), "max": round(float(arr.max()), 1),
        "n_over_1280": int((arr > 1280.0).sum()),
        "excl_over_1280": {"n": len(clean), "mean": round(float(clean.mean()), 1), "p50": round(float(np.median(clean)), 1),
                           "p95": round(float(np.percentile(clean, 95)), 1), "max": round(float(clean.max()), 1)} if len(clean) else None,
    }
    res["max_backlog_s"] = round(max(r["max_backlog_s"] for r in items.values()), 3)
    res["worker_busy_rtf_raw"] = main_an["scenarios"][tag]["summary"]["worker_busy_rtf"]
    res["audio_s"] = round(audio, 2)
    return res

summary = {
    "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    "environment": {"threads": 2, "intra_op": 2, "inter_op": 1, "shared_encoder_sessions": 1,
                    "pacing": "realtime 100 ms audio ticks (1600 samples), committed stream called first, provisional second",
                    "data": "5 Libri (3 clean + 2 other, sv_lib.load_libri_raw(3,2)) + TV 43.37 s; total 75.81 s"},
    "configs": main_raw["configs"],
    "main": {"scenarios": {}, "per_utt": {}},
    "quality_unpaced": {},
    "extra_long_stability": {},
    "smoke": {},
}
for tag, sc in main_an["scenarios"].items():
    s = sc["summary"]
    row = {
        "first_visual_text_s_mean": s["first_visual_text_s"]["mean"],
        "first_visual_text_s_range": [s["first_visual_text_s"]["min"], s["first_visual_text_s"]["max"]],
        "first_prov_text_s_mean": (s.get("first_prov_text_s") or {}).get("mean"),
        "first_committed_text_s_mean": s["first_committed_text_s"]["mean"],
        "prov_visual_lag_wall_s": s.get("prov_visual_lag_wall_s_pooled"),
        "prov_lag_intrinsic_s": s.get("prov_lag_intrinsic_s_pooled"),
        "committed_lag_wall_s": s["committed_lag_wall_s_pooled"],
        "committed_lag_intrinsic_s": s["committed_lag_intrinsic_s_pooled"],
        "provisional_wer_corpus": s.get("provisional_wer_corpus"),
        "committed_wer_corpus": s["committed_wer_corpus"],
        "provisional_wer_by_set": {k: s.get(f"provisional_wer_{k}") for k in ("test-clean", "test-other", "tv")},
        "committed_wer_by_set": {k: s.get(f"committed_wer_{k}") for k in ("test-clean", "test-other", "tv")},
        "enc_rtf_total_raw": s["enc_rtf_total"],
        "enc_rtf_by_label": s["enc_rtf_by_label"],
        "worker_busy_rtf": s["worker_busy_rtf"],
        "committed_equals_baseline_all": s.get("committed_equals_baseline_all"),
        "frame_grid_match_all": s.get("frame_grid_match_all"),
        "reconciliation_counts": s.get("reconciliation_counts"),
        "reconciliation_token_edits_at_commit": s.get("reconciliation_token_edits_at_commit"),
        "reconciliation_committed_tokens": s.get("reconciliation_committed_streaming_tokens"),
        "visible_line_word_edits": s.get("visible_line_word_edits"),
        "visible_line_changed_commits": s.get("visible_line_changed_commits"),
        "visible_line_commits_total": s.get("visible_line_commits_total"),
        "dim_lifespan_s": s.get("dim_lifespan_s_pooled"),
    }
    summary["main"]["scenarios"][tag] = {"table_row": row, "timing": clean_timing(tag)}
    summary["main"]["per_utt"][tag] = {}
    for iid, u in main_an["per_utt"][tag].items():
        summary["main"]["per_utt"][tag][iid] = {
            "ref": u["ref"], "audio_s": u["audio_s"],
            "first_committed_text_s": u["first_committed_text_s"],
            "first_prov_text_s": u.get("first_prov_text_s"),
            "first_visual_text_s": u.get("first_visual_text_s"),
            "committed_lag_wall_s": u["committed_tokens"]["lag_wall_s"],
            "prov_lag_wall_s": (u.get("prov_tokens") or {}).get("lag_wall_s"),
            "committed_wer": u["committed_wer"], "committed_cer": u["committed_cer"],
            "provisional_wer_full": u.get("provisional_wer_full"),
            "provisional_cer_full": u.get("provisional_cer_full"),
            "committed_text": u["committed_text"],
            "provisional_text_full": u.get("provisional_text_full"),
            "reconciliation": ({k: v for k, v in u["reconciliation"].items() if k not in ("commits",)} if "reconciliation" in u else None),
            "timing": {k: v for k, v in u["timing"].items() if k not in ("committed", "prov")},
        }
# quality WER all6 & long5, detector highlights
for cfg, e in qual_an["main"].items():
    rows = qual_raw["main"][cfg]
    sel = [r for r in rows if r["item_id"] != "test-other:0"]
    summary["quality_unpaced"][cfg] = {
        "streaming_wer_all6": e["streaming_wer_corpus"], "streaming_cer_all6": e["streaming_cer_corpus"],
        "streaming_wer_long5_excl_short": round(corpus_wer([r["ref"] for r in sel], [r["text_streaming"] for r in sel]), 4),
        "streaming_cer_long5_excl_short": round(corpus_cer([r["ref"] for r in sel], [r["text_streaming"] for r in sel]), 4),
        "by_set": {k: e.get(f"streaming_wer_{k}") for k in ("test-clean", "test-other", "tv")},
        "flagged_n": e["flagged_n"], "alerts": e["alerts"], "empty_streaming_text_n": e["empty_streaming_text_n"],
        "per_utt": [{k: p[k] for k in ("item_id", "dur_s", "wer", "n_tokens", "n_chunks", "n_zero_speech_chunks",
                                       "max_zero_speech_run", "tokens_per_speech_s", "collapse_flagged", "collapse_alert",
                                       "text_streaming")} for p in e["per_utt"]],
    }
for cfg, e in qual_an["extra_long"].items():
    summary["extra_long_stability"][cfg] = e
# smoke
for tag, r in smoke["scenarios"].items():
    summary["smoke"][tag] = {
        "item": r["item_id"], "audio_s": r["audio_s"],
        "committed_text": r["finish"]["committed"]["text"],
        "committed_n_tokens": r["finish"]["committed"]["n_streaming_tokens"],
        "prov_text_full": r["finish"].get("prov", {}).get("provisional_text"),
        "prov_n_tokens": r["finish"].get("prov", {}).get("n_streaming_tokens"),
        "prov_feed_events": [(e["chunk"], e["n_tokens"], e["wall_s"]) for e in r["events"].get("prov", []) if e["phase"] == "feed"],
        "final_wall_s": r["finish"]["committed"]["wall_after_s"],
    }
(OUT / "provisional_display_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote provisional_display_summary.json", (OUT / "provisional_display_summary.json").stat().st_size)
