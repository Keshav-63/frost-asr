#!/usr/bin/env python3
"""Isolate RunningNormalizer(8,16) vs chunk0_lookahead on calib_dev & dev_screen ONLY.

Strict split discipline: NO locked evaluations touched (libri90, long47, canaries,
tv, paced22 are never loaded). Single q=8 encoder session, memory-only graph,
HeavyLock, onnxruntime==1.22.0, threads=2.

Tests 3 arms (+ existing baseline reference loaded from JSON):
  - c0a6_n8_16  : Q8/A6 steady, chunk0_A=6,  RunningNormalizer(8,16) [128, 192, 256...]
  - c0a8_n8_16  : Q8/A6 steady, chunk0_A=8,  RunningNormalizer(8,16) [exact 128!]
  - c0a16_n8_16 : Q8/A6 steady, chunk0_A=16, RunningNormalizer(8,16) [exact 192, control]
  - c0a8_n8_8   : Q8/A6 steady, chunk0_A=8,  RunningNormalizer(8,8)  [check exact 128 w/ Q8+A8 block]

Also runs a fast paced 1x pass on dev_screen for the best non-16 arm (if it passes
or ties c0a16_n8_16 on calib_dev + dev_screen) — or we pace all 3 novel arms on
dev_screen? No, 30 clips * 240s audio = 4 min per paced arm; run unpaced screening
first (~60 s total for all 4 arms on calib_dev+dev_screen!), then pace ONLY the
winner(s) with chunk0_A <= 8!
"""
from __future__ import annotations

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
from experiments import frost_q8h14_confirm_dev_screen as hc  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import frost_step2_fast_checks as s2fc  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


def _pct(vals: list[float], q: float):
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 5) if vals else None


def main() -> int:
    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    model_dir = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    manifest = dsp.load_frozen_split(Path(s3.DEFAULT_SPLIT_JSON).resolve())
    calib_dev = sorted(s3.load_pair_items(manifest["splits"]["calib_dev"], role="calib_dev"),
                       key=lambda x: str(x["key"]))
    dev_screen = sorted(s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen"),
                        key=lambda x: str(x["key"]))
    h14_doc = json.loads((ROOT / "results" / "frost_q8h14_dev_screen.json").read_text(encoding="utf-8"))
    cd_base_ed = [int(r["edits"]) for r in h14_doc["calib_dev_arms"]["Q8A6_BASE"]["per_clip"]]
    ds_base_ed = [int(r["base_edits"]) for r in h14_doc["dev_screen_arms"]["Q8H14_C0A16_N8_16"]["per_clip"]]
    s2_raw = json.loads((ROOT / "results" / "frost_stage2_devl_p3z_dev_screen.raw_cache.json").read_text(encoding="utf-8"))
    wn = e1a.get_whisper_normalizer()

    print("Normalizer schedules:")
    for nq, na in [(8, 6), (8, 8), (8, 16)]:
        print(f"  N({nq},{na}) -> {se.RunningNormalizer.geometry_schedule(nq, na)}", flush=True)

    arms = [
        ("C0A6_N8_16",  6,  8, 16),
        ("C0A8_N8_16",  8,  8, 16),
        ("C0A8_N8_8",   8,  8, 8),
        ("C0A16_N8_16", 16, 8, 16),
    ]

    out = {
        "schema": "frost.ablate_norm_c0a.v1",
        "evidence_label": "MEASURED",
        "locked_eval_run": False,
        "ort_version": ort_ver,
        "threads": 2,
        "calib_dev_arms": {},
        "dev_screen_arms": {},
        "paced_dev_screen": {},
    }
    t0 = time.perf_counter()

    with s3.HeavyLock(verbose=True, max_wait_s=120.0):
        sess = se.build_encoder_session(
            enc_path, lookahead_q=8, threads=2, cache_dir=None,
            verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        try:
            for nm, c0a, nq, na in arms:
                enc = e1a.LookaheadEncoder(
                    sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                    mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                    conv_halo="mean",
                    chunk0_lookahead=(c0a if c0a != 6 else None),
                    chunk0_conv_halo=("mean" if c0a != 6 else None))
                cd_r = [hc._run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=nq, norm_a=na) for it in calib_dev]
                ds_r = [hc._run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=nq, norm_a=na) for it in dev_screen]
                out["calib_dev_arms"][nm] = hc._summarize(
                    nm, calib_dev, cd_r, base_edits=cd_base_ed, wn=wn,
                    config_info={"Q": 8, "A": 6, "chunk0_A": c0a, "norm": f"{nq}/{na}"})
                out["dev_screen_arms"][nm] = hc._summarize(
                    nm, dev_screen, ds_r, base_edits=ds_base_ed, wn=wn,
                    config_info={"Q": 8, "A": 6, "chunk0_A": c0a, "norm": f"{nq}/{na}"})
                z_hyps = [s2_raw["p3b_utt_rep1"][str(it["key"])]["text"] if r["collapse_flagged"] else r["hypothesis"]
                          for it, r in zip(dev_screen, ds_r)]
                z_rows = [{**r, "hypothesis": h, "oasr_wer": ec.oasr_wer_per_utterance(str(it["ref"]), h)}
                          for it, r, h in zip(dev_screen, ds_r, z_hyps)]
                out["dev_screen_arms"][f"{nm}_PLUS_P3Z_STOCK"] = hc._summarize(
                    f"{nm}_PLUS_P3Z_STOCK", dev_screen, z_rows, base_edits=ds_base_ed, wn=wn,
                    config_info={"base": nm, "eos_verify": "z1_stock_single_shot_utt"})
                ca, da, za = out["calib_dev_arms"][nm], out["dev_screen_arms"][nm], out["dev_screen_arms"][f"{nm}_PLUS_P3Z_STOCK"]
                print(f"[ablate] {nm:12s} | cd={ca['accuracy']['wer_percent']:6.3f}%({ca['accuracy']['edits']:2d},Z1={ca['safety']['collapse_rows']}) "
                      f"| ds={da['accuracy']['wer_percent']:6.3f}%({da['accuracy']['edits']:2d}/640,Z1={da['safety']['collapse_rows']},RTF={da['compute']['compute_rtf']:.4f},reg={da['paired_vs_base']['regressed_clips']}) "
                      f"| +P3Z={za['accuracy']['wer_percent']:6.3f}%({za['accuracy']['edits']:2d}/640)", flush=True)

            # Pick the best fast arm (chunk0_A <= 8) by pooled calib_dev+dev_screen edits to pace on dev_screen!
            fast_cands = [a for a in arms if a[1] <= 8]
            best_fast = min(
                fast_cands,
                key=lambda a: (
                    out["calib_dev_arms"][a[0]]["accuracy"]["edits"]
                    + out["dev_screen_arms"][a[0]]["accuracy"]["edits"],
                    a[1],
                ),
            )
            nm, c0a, nq, na = best_fast
            print(f"[ablate] pacing best fast arm on dev_screen: {nm} (c0A={c0a}, N={nq}/{na})", flush=True)
            cfg = s3.GeometryConfig(name=nm.lower(), role="diagnostic", core_q=8, lookahead=6,
                                    halo="mean", description=f"Fast norm ablation {nm}")
            enc = e1a.LookaheadEncoder(
                sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                conv_halo="mean",
                chunk0_lookahead=(c0a if c0a != 6 else None),
                chunk0_conv_halo=("mean" if c0a != 6 else None))
            fp_w, prev_st, stab_st, p_rows = [], [], [], []
            tot_enc = tot_dec = tot_pdec = tot_aud = 0.0
            for it in dev_screen:
                k = str(it["key"])
                raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                ad = s2fc._AlignedDualStateAdapter(
                    enc, tdt_dec, cfg, raw, segment_id=k, norm_q=nq, norm_a=na, chunk0_a=c0a)
                trow = paced.run_paced_utterance(
                    ad, raw, key=k, dataset="dev_screen", config=cfg.name,
                    rate=1.0, feed_ms=100.0, clock=paced.MonotonicClock(),
                    measurement_label="MEASURED",
                    source_dur_s=float(it.get("dur_s") or 0.0),
                    row_id=f"dev_screen:{k}:{cfg.name}")
                ad.restore()
                enc_s, dec_s = s3.chunk_work_seconds(trow["chunks"])
                tot_enc += enc_s
                tot_dec += dec_s
                tot_pdec += float(ad.preview_decode_s)
                tot_aud += float(raw.shape[1]) * 0.01
                p_evs = list(ad.preview_events)
                c_evs = list(ad.committed_events)
                fps = [float(e["event_wall_s"]) for e in p_evs if e["text"]]
                if fps:
                    fp_w.append(min(fps))
                for e in p_evs:
                    for tk in e.get("tokens", []):
                        if int(e["revision"]) >= 1:
                            prev_st.append(float(tk["lag_s"]))
                for e in c_evs:
                    for tk in e.get("tokens", []):
                        if int(e["revision"]) >= 1:
                            stab_st.append(float(tk["lag_s"]))
                p_rows.append({"key": k, "preview_events": p_evs,
                               "preview_survival": lp.preview_survival(p_evs, ad.tdt.trace)})
            out["paced_dev_screen"][nm] = {
                "compute_rtf_main": round((tot_enc + tot_dec + tot_pdec) / tot_aud, 6),
                "first_preview_p50_s": _pct(fp_w, 50),
                "first_preview_p95_s": _pct(fp_w, 95),
                "preview_lag_steady_p50_s": _pct(prev_st, 50),
                "preview_lag_steady_p95_s": _pct(prev_st, 95),
                "stable_lag_steady_p50_s": _pct(stab_st, 50),
                "stable_lag_steady_p95_s": _pct(stab_st, 95),
                "survival_h0": round(float(dsp._survival_pool(p_rows)["pooled"]["survival"]), 6),
                "visible_retraction": round(float(dsp.visible_revision_metrics(p_rows)["visible_word_retraction_rate"]), 6),
            }
            print(f"[ablate:paced] {nm}: {json.dumps(out['paced_dev_screen'][nm])}", flush=True)
        finally:
            del tdt_dec, sess
            gc.collect()

    out["wall_s"] = round(time.perf_counter() - t0, 3)
    out["peak_rss_mb"] = round(float(getattr(psutil.Process().memory_info(), "peak_wset",
                                             psutil.Process().memory_info().rss)) / (1024.0 ** 2), 2)
    out_path = ROOT / "results" / "frost_ablate_norm_c0a_dev_screen.json"
    s3._write_json_atomic(out_path, s3.to_jsonable(out))
    print(f"WROTE {out_path} ({out['wall_s']}s, peak_rss={out['peak_rss_mb']}MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
