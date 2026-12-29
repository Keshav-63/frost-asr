#!/usr/bin/env python3
"""Stage-4 P3C causal selective EOS refinement evaluation (ZERO ORT).

Reads:
- Stage-2 raw cache (results/frost_stage2_devl_p3z_dev_screen.raw_cache.json)
- Stage-3 JSON (results/frost_stage3_tier_a_dev_screen.json) with p3c_join_features
  for disjoint calib_dev (10 clips) and dev_screen (30 clips).

Strictly reference-free, causal triggers fitted ONLY on disjoint calib_dev, then
evaluated FROZEN on dev_screen against random-matched same-audio-fraction controls
(10,000 Monte Carlo draws).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402

DEFAULT_S2_RAW = ROOT / "results" / "frost_stage2_devl_p3z_dev_screen.raw_cache.json"
DEFAULT_S2_OUT = ROOT / "results" / "frost_stage2_devl_p3z_dev_screen.json"
DEFAULT_S3_OUT = ROOT / "results" / "frost_stage3_tier_a_dev_screen.json"
DEFAULT_OUT = ROOT / "results" / "frost_stage4_p3c_dev_screen.json"
QUIET_PACED_Q8A6_RTF = 0.133607  # results/frost_q8a6_dual_state_preview.json


def _utt_features(rec: dict) -> dict:
    """Compute strictly causal, reference-free features from Q8/A6 join stats."""
    js_list = list(rec.get("join_stats") or [])
    chunks = list(rec.get("chunks") or [])
    lp_means = [float(j["token_logprob_mean"]) for j in js_list if j.get("token_logprob_mean") is not None]
    lp_mins = [float(j["token_logprob_min"]) for j in js_list if j.get("token_logprob_min") is not None]
    pb_means = [float(j["p_blank_mean"]) for j in js_list if j.get("p_blank_mean") is not None]
    ch01_lp_mins = [float(j["token_logprob_min"]) for j in js_list[:2] if j.get("token_logprob_min") is not None]
    ch01_pb = [float(j["p_blank_mean"]) for j in js_list[:2] if j.get("p_blank_mean") is not None]
    n_ambig = sum(1 for j in js_list if j.get("p_blank_mean") is not None and 0.10 <= float(j["p_blank_mean"]) <= 0.90)
    z1_mc4, _ = s2._z1_confirmed_mincore(
        [{"chunk": c["chunk"], "core": c["core"], "emitted_after": (c["chunk"] + 1) * 8,
          "n_tokens": c["n_tokens"], "speech_active": True} for c in chunks],
        min_core=4)
    has_digit = any(ch.isdigit() for ch in str(rec.get("hypothesis") or ""))
    return {
        "z1_mc4": bool(z1_mc4),
        "z1_stock": bool(rec.get("collapse_flagged")),
        "has_digit": bool(has_digit),
        "n_ambig": int(n_ambig),
        "ambig_frac": (n_ambig / len(js_list)) if js_list else 0.0,
        "ch01_lp_min": min(ch01_lp_mins) if ch01_lp_mins else 0.0,
        "ch01_pb_mean": float(np.mean(ch01_pb)) if ch01_pb else 0.0,
        "utt_lp_mean": float(np.mean(lp_means)) if lp_means else 0.0,
        "utt_lp_min": min(lp_mins) if lp_mins else 0.0,
        "utt_pb_mean": float(np.mean(pb_means)) if pb_means else 0.0,
    }


def _random_matched_eval(base_ed: np.ndarray, ref_ed: np.ndarray, audio_s: np.ndarray,
                         target_frac: float, n_draws: int = 10000, seed: int = 20261229) -> dict:
    """Monte Carlo random refinement at the same expected audio fraction."""
    rng = np.random.default_rng(seed)
    n = len(base_ed)
    if target_frac <= 0.0:
        return {"mean_edits": float(base_ed.sum()), "std_edits": 0.0, "p_beats_random": 1.0}
    if target_frac >= 1.0:
        return {"mean_edits": float(ref_ed.sum()), "std_edits": 0.0, "p_beats_random": 1.0}
    draws = rng.random((n_draws, n)) < target_frac
    ed_mat = np.where(draws, ref_ed[None, :], base_ed[None, :])
    tot = ed_mat.sum(axis=1)
    return {
        "mean_edits": round(float(tot.mean()), 3),
        "std_edits": round(float(tot.std()), 3),
        "mean_audio_frac": round(float((draws * audio_s[None, :]).sum(axis=1).mean() / audio_s.sum()), 4),
        "draws_edits": tot,
    }


def _pick_threshold_on_calib(cd_feats: list[dict], cd_base: list[int], cd_off: list[int],
                             cd_aud: list[float], feat: str, *, direction: str,
                             max_audio_frac: float = 0.50) -> float | None:
    """Pick threshold on disjoint calib_dev maximizing net edit gain within max_audio_frac."""
    vals = sorted({float(f[feat]) for f in cd_feats})
    if not vals:
        return None
    tot_aud = sum(cd_aud)
    best_gain = -1
    best_thr = None
    best_frac = 2.0
    for thr in vals:
        mask = [(f[feat] <= thr if direction == "le" else f[feat] >= thr) or f["z1_mc4"] for f in cd_feats]
        frac = sum(a for a, m in zip(cd_aud, mask) if m) / tot_aud
        if frac > max_audio_frac:
            continue
        gain = sum(b - o for b, o, m in zip(cd_base, cd_off, mask) if m)
        if (gain > best_gain) or (gain == best_gain and frac < best_frac):
            best_gain, best_thr, best_frac = gain, thr, frac
    return best_thr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s2-raw", default=str(DEFAULT_S2_RAW))
    ap.add_argument("--s2-json", default=str(DEFAULT_S2_OUT))
    ap.add_argument("--s3-json", default=str(DEFAULT_S3_OUT))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)

    s2_raw = json.loads(Path(args.s2_raw).read_text(encoding="utf-8"))
    s2_doc = json.loads(Path(args.s2_json).read_text(encoding="utf-8"))
    s3_doc = json.loads(Path(args.s3_json).read_text(encoding="utf-8"))
    jf = s3_doc.get("p3c_join_features") or s3_doc["calibration_logs"]["p3c_join_features"]
    cd_recs = jf["calib_dev"]
    ds_recs = jf["dev_screen"]

    keys = list(s2_raw["expected_keys"])
    ds_by_k = {str(r["key"]): r for r in ds_recs}
    # Assert exact key alignment
    assert set(keys) == set(ds_by_k.keys())

    # Extract causal features
    cd_feats = [_utt_features(r) for r in cd_recs]
    ds_feats = [_utt_features(ds_by_k[k]) for k in keys]
    cd_base = [int(r["oasr_edits"]) for r in cd_recs]
    cd_off = [int(r["offline_utt_edits"]) for r in cd_recs]
    cd_aud = [float(r["audio_s"]) for r in cd_recs]

    # Per-clip edits & refine times from Stage-2 (single_shot_utterance backend)
    refs = []
    q8_ed = []
    off_ed = []
    off_t = []
    aud_s = []
    ref_n = []
    for k in keys:
        q = s2_raw["q8_rep1"][k]
        o1, o2 = s2_raw["p3b_utt_rep1"][k], s2_raw["p3b_utt_rep2"][k]
        r_txt = str(ds_by_k[k]["ref"])
        refs.append(r_txt)
        q_sc = ec.oasr_wer_per_utterance(r_txt, q["hypothesis"])
        o_sc = ec.oasr_wer_per_utterance(r_txt, o1["text"])
        q8_ed.append(int(q_sc["edits"]))
        off_ed.append(int(o_sc["edits"]))
        ref_n.append(int(q_sc["N"]))
        off_t.append(0.5 * (float(o1["refine_s"]) + float(o2["refine_s"])))
        aud_s.append(float(ds_by_k[k]["audio_s"]))

    q8_arr = np.asarray(q8_ed, dtype=np.int64)
    off_arr = np.asarray(off_ed, dtype=np.int64)
    aud_arr = np.asarray(aud_s, dtype=np.float64)
    n_arr = np.asarray(ref_n, dtype=np.int64)
    tot_aud = float(aud_arr.sum())
    tot_n = int(n_arr.sum())

    # Fit thresholds STRICTLY on disjoint calib_dev (10 clips)
    rules: dict[str, tuple[str, list[bool]]] = {}
    rules["P3Z_MINCORE4"] = ("z1_mc4", [f["z1_mc4"] for f in ds_feats])
    rules["P3Z_STOCK"] = ("z1_stock", [f["z1_stock"] for f in ds_feats])
    rules["P3C_Z1_OR_DIGIT"] = ("z1_mc4 or has_digit", [f["z1_mc4"] or f["has_digit"] for f in ds_feats])

    tuned_info = {}
    for arm_nm, feat, direction, cap in [
        ("P3C_Z1_OR_CH01_LP_MIN", "ch01_lp_min", "le", 0.50),
        ("P3C_Z1_OR_UTT_LP_MIN", "utt_lp_min", "le", 0.50),
        ("P3C_Z1_OR_UTT_LP_MEAN", "utt_lp_mean", "le", 0.50),
        ("P3C_Z1_OR_AMBIG_FRAC", "ambig_frac", "ge", 0.50),
        ("P3C_Z1_OR_N_AMBIG", "n_ambig", "ge", 0.50),
    ]:
        thr = _pick_threshold_on_calib(cd_feats, cd_base, cd_off, cd_aud, feat, direction=direction, max_audio_frac=cap)
        if thr is None:
            continue
        mask = [((f[feat] <= thr if direction == "le" else f[feat] >= thr) or f["z1_mc4"]) for f in ds_feats]
        rules[arm_nm] = (f"z1_mc4 or ({feat} {direction} {thr:.6f})", mask)
        tuned_info[arm_nm] = {"feature": feat, "direction": direction, "calib_dev_threshold": thr, "cap_audio_frac": cap}

    # Add DEVL 100% comparator
    rules["P3B_DEVL_ALL_UTT"] = ("always", [True] * len(keys))

    s2_ctrl_rtf = float(s2_doc["arms"]["CTRL_Q8A6_BASE"]["compute"]["compute_rtf"])
    results = {}
    for nm, (desc, mask) in rules.items():
        m_arr = np.asarray(mask, dtype=bool)
        cand_ed = np.where(m_arr, off_arr, q8_arr)
        ed_sum = int(cand_ed.sum())
        aud_frac = float(aud_arr[m_arr].sum() / tot_aud)
        ref_s = float(sum(t for t, m in zip(off_t, mask) if m))
        ref_rtf = ref_s / tot_aud
        rm = _random_matched_eval(q8_arr, off_arr, aud_arr, aud_frac)
        p_vs_rand = None
        if "draws_edits" in rm:
            p_vs_rand = round(float(np.mean(rm["draws_edits"] <= ed_sum)), 4)
            del rm["draws_edits"]
        boot = s2._bootstrap_paired_delta(q8_ed, cand_ed.tolist(), ref_n)
        helped = [(keys[i], int(q8_ed[i]), int(cand_ed[i])) for i in range(len(keys)) if cand_ed[i] < q8_ed[i]]
        hurt = [(keys[i], int(q8_ed[i]), int(cand_ed[i])) for i in range(len(keys)) if cand_ed[i] > q8_ed[i]]
        results[nm] = {
            "rule": desc,
            "oasr_wer_percent": round(100.0 * ed_sum / tot_n, 5),
            "edits": ed_sum,
            "delta_edits_vs_q8a6": int(ed_sum - int(q8_arr.sum())),
            "n_triggered": int(m_arr.sum()),
            "refined_audio_fraction": round(aud_frac, 4),
            "refinement_s": round(ref_s, 4),
            "refinement_rtf": round(ref_rtf, 5),
            "proj_quiet_total_rtf": round(QUIET_PACED_Q8A6_RTF + ref_rtf, 5),
            "contended_s2_total_rtf": round(s2_ctrl_rtf + ref_rtf, 5),
            "helped_clips": helped,
            "regressed_clips": hurt,
            "bootstrap_vs_q8a6": boot,
            "random_matched_control": {**rm, "p_rand_le_observed": p_vs_rand},
        }

    # Holm correction over non-control P3C arms
    p3c_names = [nm for nm in results if nm.startswith("P3C_")]
    holm = s2._holm_bonferroni({nm: results[nm]["bootstrap_vs_q8a6"]["p_two_sided_bootstrap"] for nm in p3c_names})
    for nm, adj in holm.items():
        results[nm]["bootstrap_vs_q8a6"]["p_holm_adjusted"] = adj

    # Also print calib_dev diagnostic (how many errors exist on calib_dev!)
    out_doc = {
        "schema": "frost.stage4_p3c_causal.v1",
        "zero_ort": True,
        "tune_split": "calib_dev (10 clips, disjoint)",
        "eval_split": "dev_screen (30 clips, frozen)",
        "calib_dev_summary": {
            "n_clips": len(cd_recs),
            "q8_edits": sum(cd_base),
            "offline_utt_edits": sum(cd_off),
            "per_clip": [
                {"key": r["key"], "q8_edits": b, "off_edits": o, "audio_s": r["audio_s"], **f}
                for r, b, o, f in zip(cd_recs, cd_base, cd_off, cd_feats)
            ],
        },
        "tuned_rules": tuned_info,
        "arms": results,
    }
    out_path = Path(args.out_json).resolve()
    s3._write_json_atomic(out_path, s3.to_jsonable(out_doc))
    print(f"=== STAGE 4 P3C SUMMARY ({out_path}) ===")
    print(f"  calib_dev: Q8={sum(cd_base)} -> OFF_utt={sum(cd_off)} edits across {len(cd_recs)} clips")
    for nm, r in results.items():
        print(f"  {nm:24s} | OASR={r['oasr_wer_percent']:6.3f}% ({r['edits']:2d}/640, d={r['delta_edits_vs_q8a6']:+3d}) "
              f"| trig={r['n_triggered']:2d}/30 ({r['refined_audio_fraction']*100:5.1f}% aud) "
              f"| qRTF={r['proj_quiet_total_rtf']:.4f} | rand={r['random_matched_control']['mean_edits']:.1f} "
              f"(p={r['random_matched_control']['p_rand_le_observed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
