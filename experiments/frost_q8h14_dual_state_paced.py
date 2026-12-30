#!/usr/bin/env python3
"""Paced dual-state preview validation for Q8H14_C0A16_N8_6 (+ P3Z_STOCK EOS verify) on dev_screen.

Measures real work-conserving 1x stream-clock metrics:
- steady preview lag p50/p95 (model_clock, gate_eligible=false)
- first_preview / first_commit wall times (TTFT impact of chunk0_A=16!)
- stable lag p50/p95, coverage, LCS token survival, visible retraction
- compute RTF (enc + stable_dec + preview_dec + optional P3Z refinement_s)
- exact Q8H14_C0A16_N8_6 identity vs frost_q8h14_dev_screen.json
- single_shot_encode EOS verify on Z1-flagged clips ONLY (non-flagged bit-exact!)
Strictly dev_screen ONLY (no locked eval, memory-only graph, HeavyLock, ort==1.22.0, threads=2).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "frost_q8h14_dual_state_paced_dev_screen.json"
DEFAULT_H14_REF = ROOT / "results" / "frost_q8h14_dev_screen.json"
DEFAULT_S3_CKPT = s3.WAVE17 / "step3_ckpt" / "baseline" / "rows.jsonl"


def _pct(vals: list[float], q: float):
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 5)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--h14-ref-json", default=str(DEFAULT_H14_REF))
    ap.add_argument("--step3-ckpt", default=str(DEFAULT_S3_CKPT))
    ap.add_argument("--chunk0-a", type=int, default=16)
    ap.add_argument("--lock-max-wait", type=float, default=120.0)
    args = ap.parse_args(argv)

    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    manifest = dsp.load_frozen_split(Path(args.split_json).resolve())
    items = sorted(s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen"),
                   key=lambda x: str(x["key"]))
    h14_ref = json.loads(Path(args.h14_ref_json).read_text(encoding="utf-8"))
    ref_arm_key = f"Q8H14_C0A{args.chunk0_a}_N8_6"
    h14_ref_by_k = {r["key"]: r for r in h14_ref["dev_screen_arms"][ref_arm_key]["per_clip"]}
    base_q8_by_k = {r["key"]: int(r["base_edits"]) for r in h14_ref["dev_screen_arms"][ref_arm_key]["per_clip"]}
    wn = e1a.get_whisper_normalizer()

    model_dir = Path(args.model_dir).resolve()
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    cfg = s3.GeometryConfig(
        name=f"q8h14_c0a{args.chunk0_a}", role="diagnostic", core_q=8, lookahead=6,
        halo="mean", description=f"Q8/A6 steady + chunk0_lookahead={args.chunk0_a} mean-halo")

    rows_out = []
    first_prev_walls = []
    first_comm_walls = []
    prev_lags_all = []
    steady_prev_lags = []  # chunk >= 1
    stable_lags_all = []
    steady_stable_lags = []  # chunk >= 1
    z1_refine_s_list = []
    total_prev_dec_s = 0.0
    total_enc_s = 0.0
    total_dec_s = 0.0
    total_aud_s = 0.0
    exact_vs_h14 = 0
    t0_all = time.perf_counter()

    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        sess = se.build_encoder_session(
            enc_path, lookahead_q=8, threads=2, cache_dir=None,
            verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        enc = e1a.LookaheadEncoder(
            sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
            conv_halo="mean", chunk0_lookahead=int(args.chunk0_a), chunk0_conv_halo="mean")
        try:
            for i, it in enumerate(items, 1):
                k = str(it["key"])
                raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                holder = {}

                def factory(enc_obj, tdt_d, geom, r_mel):
                    ad = dsp.DualStatePreviewAdapter(enc_obj, tdt_d, geom, r_mel, segment_id=k)
                    holder["adapter"] = ad
                    return ad

                trow = paced.run_paced_utterance(
                    factory(enc, tdt_dec, cfg, raw), raw, key=k, dataset="dev_screen",
                    config=cfg.name, rate=1.0, feed_ms=100.0,
                    clock=paced.MonotonicClock(), measurement_label="MEASURED",
                    source_dur_s=float(it.get("dur_s") or 0.0), row_id=f"dev_screen:{k}:{cfg.name}")
                ad = holder["adapter"]
                ad.restore()
                text = trow["committed_text"]
                if text == h14_ref_by_k[k]["hypothesis"]:
                    exact_vs_h14 += 1

                # Collapse check
                col = e2e._collapse_fields(ad.chunks, text)
                z1_stock = bool(col["collapse_flagged"])
                ref_s = 0.0
                final_hyp = text
                if z1_stock:
                    u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
                    rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
                    ref_s = float(rs["refine_s"])
                    final_hyp = rs["text"]
                z1_refine_s_list.append(ref_s)

                enc_s, dec_s = s3.chunk_work_seconds(trow["chunks"])
                total_enc_s += enc_s
                total_dec_s += dec_s
                total_prev_dec_s += float(ad.preview_decode_s)
                aud_s = float(raw.shape[1]) * 0.01
                total_aud_s += aud_s

                # Timings
                p_evs = list(ad.preview_events)
                c_evs = list(ad.committed_events)
                fp_list = [float(e["event_wall_s"]) for e in p_evs if e["text"]]
                fc_list = [float(e["event_wall_s"]) for e in c_evs if e["tokens"]]
                if fp_list:
                    first_prev_walls.append(min(fp_list))
                if fc_list:
                    first_comm_walls.append(min(fc_list))
                for e in p_evs:
                    for tk in e.get("tokens", []):
                        lg = float(tk["lag_s"])
                        prev_lags_all.append(lg)
                        if int(e["revision"]) >= 1:
                            steady_prev_lags.append(lg)
                for e in c_evs:
                    for tk in e.get("tokens", []):
                        lg = float(tk["lag_s"])
                        stable_lags_all.append(lg)
                        if int(e["revision"]) >= 1:
                            steady_stable_lags.append(lg)

                # Minimal event summary + survival
                surv = lp.preview_survival(p_evs, ad.tdt.trace)
                rows_out.append({
                    "key": k, "ref": str(it["ref"]), "audio_s": round(aud_s, 4),
                    "hypothesis": text, "final_hyp_with_p3z": final_hyp,
                    "oasr_h14": ec.oasr_wer_per_utterance(str(it["ref"]), text),
                    "oasr_h14_p3z": ec.oasr_wer_per_utterance(str(it["ref"]), final_hyp),
                    "base_q8_edits": base_q8_by_k[k],
                    "z1_stock": z1_stock, "refine_s": round(ref_s, 6),
                    "empty": bool(col["empty"]), "loop_4gram": bool(col["loop_4gram"]),
                    "preview_decode_s": round(float(ad.preview_decode_s), 6),
                    "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
                    "preview_survival": surv,
                    "preview_events": p_evs,
                    "first_preview_s": min(fp_list) if fp_list else None,
                    "first_commit_s": min(fc_list) if fc_list else None,
                    "late_feed_count": int(trow["late_feed_count"]),
                })
                if i % 6 == 0 or z1_stock:
                    print(f"[q8h14-paced] {i}/30 {k} ed={rows_out[-1]['oasr_h14']['edits']} "
                          f"p3z={rows_out[-1]['oasr_h14_p3z']['edits']} z1={z1_stock} "
                          f"fp={rows_out[-1]['first_preview_s'] or -1:.3f}s", flush=True)
        finally:
            del enc, tdt_dec, sess
            gc.collect()

    refs = [r["ref"] for r in rows_out]
    h14_hyps = [r["hypothesis"] for r in rows_out]
    p3z_hyps = [r["final_hyp_with_p3z"] for r in rows_out]
    oasr_h14 = ec.oasr_wer(refs, h14_hyps, crosscheck=True)
    oasr_p3z = ec.oasr_wer(refs, p3z_hyps, crosscheck=True)
    base_ed = [r["base_q8_edits"] for r in rows_out]
    h14_ed = [int(u["edits"]) for u in oasr_h14["utterances"]]
    p3z_ed = [int(u["edits"]) for u in oasr_p3z["utterances"]]
    ref_n = [int(u["N"]) for u in oasr_h14["utterances"]]

    tot_ref_s = sum(z1_refine_s_list)
    comp_h14 = total_enc_s + total_dec_s + total_prev_dec_s
    comp_p3z = comp_h14 + tot_ref_s
    surv_pool = dsp._survival_pool(rows_out)
    vis_rev = dsp.visible_revision_metrics(rows_out)

    # Preview frame coverage
    all_evs = [e for r in rows_out for e in r["preview_events"]]
    pf = sum(max(0, int(e["encoder_end"]) - int(e["encoder_start"])) for e in all_evs)
    nc = sum(max(0, int(e["next_core_end"]) - int(e["next_core_start"])) for e in all_evs)

    peak_rss = round(float(getattr(psutil.Process().memory_info(), "peak_wset",
                                   psutil.Process().memory_info().rss)) / (1024.0 ** 2), 2)
    out_doc = {
        "schema": "frost.q8h14_dual_state_paced.v1",
        "evidence_label": "MEASURED",
        "chunk0_a": int(args.chunk0_a),
        "steady_geometry": "Q8/A6",
        "halo": "mean",
        "ort_version": ort_ver,
        "threads": 2,
        "locked_eval_run": False,
        "exact_vs_confirm_run": f"{exact_vs_h14}/30",
        "audio_s": round(total_aud_s, 4),
        "wall_s": round(time.perf_counter() - t0_all, 3),
        "peak_rss_mb": peak_rss,
        "h14_only": {
            "oasr_wer_percent": round(float(oasr_h14["pooled_wer_percent"]), 6),
            "edits": int(oasr_h14["edits"]), "S": int(oasr_h14["S"]), "D": int(oasr_h14["D"]), "I": int(oasr_h14["I"]),
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, h14_hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, h14_hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, h14_hyps)["pooled_wer_percent"]), 6),
            "whisper_proxy_wer_percent": round(100.0 * sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, h14_hyps)) / sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, h14_hyps)), 6),
            "compute_rtf": round(comp_h14 / total_aud_s, 6),
            "enc_s": round(total_enc_s, 6), "dec_s": round(total_dec_s, 6),
            "preview_decode_s": round(total_prev_dec_s, 6),
            "bootstrap_vs_q8a6": s2._bootstrap_paired_delta(base_ed, h14_ed, ref_n),
            "regressed_clips": [(r["key"], b, c) for r, b, c in zip(rows_out, base_ed, h14_ed) if c > b],
        },
        "h14_plus_p3z_stock": {
            "oasr_wer_percent": round(float(oasr_p3z["pooled_wer_percent"]), 6),
            "edits": int(oasr_p3z["edits"]), "S": int(oasr_p3z["S"]), "D": int(oasr_p3z["D"]), "I": int(oasr_p3z["I"]),
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, p3z_hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, p3z_hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, p3z_hyps)["pooled_wer_percent"]), 6),
            "whisper_proxy_wer_percent": round(100.0 * sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, p3z_hyps)) / sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, p3z_hyps)), 6),
            "compute_rtf": round(comp_p3z / total_aud_s, 6),
            "refinement_s": round(tot_ref_s, 6),
            "n_triggered": sum(1 for r in rows_out if r["z1_stock"]),
            "non_flagged_bit_exact": all(r["final_hyp_with_p3z"] == r["hypothesis"] for r in rows_out if not r["z1_stock"]),
            "bootstrap_vs_q8a6": s2._bootstrap_paired_delta(base_ed, p3z_ed, ref_n),
            "regressed_clips": [(r["key"], b, c) for r, b, c in zip(rows_out, base_ed, p3z_ed) if c > b],
        },
        "latency_model_clock": {
            "alignment_clock": "model_clock",
            "gate_eligible": False,
            "first_preview_p50_s": _pct(first_prev_walls, 50),
            "first_preview_p95_s": _pct(first_prev_walls, 95),
            "first_commit_p50_s": _pct(first_comm_walls, 50),
            "first_commit_p95_s": _pct(first_comm_walls, 95),
            "preview_lag_all_p50_s": _pct(prev_lags_all, 50),
            "preview_lag_all_p95_s": _pct(prev_lags_all, 95),
            "preview_lag_steady_p50_s": _pct(steady_prev_lags, 50),
            "preview_lag_steady_p95_s": _pct(steady_prev_lags, 95),
            "stable_lag_all_p50_s": _pct(stable_lags_all, 50),
            "stable_lag_all_p95_s": _pct(stable_lags_all, 95),
            "stable_lag_steady_p50_s": _pct(steady_stable_lags, 50),
            "stable_lag_steady_p95_s": _pct(steady_stable_lags, 95),
        },
        "preview": {
            "survival": surv_pool,
            "encoder_frame_coverage": {"preview_frames": pf, "next_core_frames": nc,
                                       "fraction": pf / nc if nc else None},
            "visible_revisions": vis_rev,
            "preview_word_wer": None,
        },
        "safety": {
            "empty_outputs": sum(1 for r in rows_out if r["empty"]),
            "loop_4gram": sum(1 for r in rows_out if r["loop_4gram"]),
            "collapse_rows": sum(1 for r in rows_out if r["z1_stock"]),
        },
        "per_clip": [{k: v for k, v in r.items() if k != "preview_events"} for r in rows_out],
    }
    out_path = Path(args.out_json).resolve()
    s3._write_json_atomic(out_path, s3.to_jsonable(out_doc))
    print(f"\n=== Q8-H14 PACED DUAL-STATE SUMMARY ({out_path}) ===")
    print(f"  identity vs confirm: {exact_vs_h14}/30")
    print(f"  H14 only : OASR={out_doc['h14_only']['oasr_wer_percent']:.4f}% ({oasr_h14['edits']}/640) | RTF={out_doc['h14_only']['compute_rtf']:.5f} | reg={out_doc['h14_only']['regressed_clips']}")
    print(f"  H14+P3Z  : OASR={out_doc['h14_plus_p3z_stock']['oasr_wer_percent']:.4f}% ({oasr_p3z['edits']}/640) | RTF={out_doc['h14_plus_p3z_stock']['compute_rtf']:.5f} | trig={out_doc['h14_plus_p3z_stock']['n_triggered']}/30")
    print(f"  Latency  : first_prev={out_doc['latency_model_clock']['first_preview_p50_s']}/{out_doc['latency_model_clock']['first_preview_p95_s']}s | prev_lag={out_doc['latency_model_clock']['preview_lag_all_p50_s']}/{out_doc['latency_model_clock']['preview_lag_all_p95_s']}s | stable_lag={out_doc['latency_model_clock']['stable_lag_all_p50_s']}/{out_doc['latency_model_clock']['stable_lag_all_p95_s']}s")
    print(f"  Preview  : surv={surv_pool['pooled']['survival']:.4f} | cov={pf/nc:.4f} | retract={vis_rev['visible_word_retraction_rate']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
