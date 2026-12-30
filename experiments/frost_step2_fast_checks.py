#!/usr/bin/env python3
"""Fast paced dev_screen checks for:
  1) Q8H14_C0A16_N8_16  (tests cutting the +0.48s N8_6 normalizer stall)
  2) Q8A6_TEMP125_IO    (Q8/A6 + Exp 2C temp tau=1.25 L19-20 WITH IOBinding)

Run each arm in its own fresh process (--arm n8_16 | --arm temp125) so peak RSS
stays low and only one encoder session is ever allocated per process.
Strictly dev_screen ONLY (no locked eval, HeavyLock, ort==1.22.0, threads=2).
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
from experiments import exp2c_future_mass as e2c  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import frost_stage3_tier_a_probes as s3p  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


def _pct(vals: list[float], q: float):
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 5)


class _AlignedDualStateAdapter(dsp.DualStatePreviewAdapter):
    """DualStatePreviewAdapter with explicit norm geometry and chunk-0 boundary."""

    def __init__(self, encoder, tdt_decoder, cfg, raw_mel: np.ndarray, *,
                 segment_id: str, norm_q: int, norm_a: int, chunk0_a: int):
        self._norm_q = int(norm_q)
        self._norm_a = int(norm_a)
        self._chunk0_a = int(chunk0_a)
        super().__init__(encoder, tdt_decoder, cfg, raw_mel, segment_id=segment_id)

    def reset(self, timeline) -> None:
        super().reset(timeline)
        self.norm = se.RunningNormalizer()
        self.norm.set_encoder_geometry(self._norm_q, self._norm_a)

    def extra_feed_frames(self, total: int) -> list[int]:
        total = int(total)
        q = int(self.cfg.core_q)
        first = se.SUBSAMPLE * (q + self._chunk0_a)
        stride = se.SUBSAMPLE * q
        ends = [first] if first <= total else []
        ends.extend(range(first + stride, total + 1, stride))
        return sorted(set(ends))


class _HideExp2cIOProxy:
    """Expose standard encoder inputs while binding Exp 2C temperature scalars on IOBinding."""

    def __init__(self, real_sess, extra_feeds: dict[str, np.ndarray]):
        self._real = real_sess
        # Keep strong references alive for ORT bind_cpu_input pointers.
        self._extra = {k: np.ascontiguousarray(v) for k, v in extra_feeds.items()}

    def __getattr__(self, name):
        return getattr(self._real, name)

    def get_inputs(self):
        return [i for i in self._real.get_inputs() if not i.name.startswith("exp2c_")]

    def io_binding(self):
        return self._real.io_binding()

    def run(self, out_names, feeds):
        merged = dict(feeds)
        merged.update(self._extra)
        return self._real.run(out_names, merged)

    def run_with_iobinding(self, io):
        for k, arr in self._extra.items():
            io.bind_cpu_input(k, arr)
        return self._real.run_with_iobinding(io)


def _run_arm(arm: str, model_dir: Path, split_json: Path, out_path: Path, lock_max_wait: float) -> int:
    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    manifest = dsp.load_frozen_split(split_json)
    items = sorted(s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen"),
                   key=lambda x: str(x["key"]))
    base_doc = json.loads((ROOT / "results" / "frost_q8a6_dual_state_preview.json").read_text(encoding="utf-8"))
    base_by_k = {str(r["key"]): int(r["oasr_wer"]["edits"]) for r in base_doc["rows"]}
    wn = e1a.get_whisper_normalizer()

    if arm == "n8_16":
        chunk0_a, norm_q, norm_a, tau = 16, 8, 16, None
        ref_doc = json.loads((ROOT / "results" / "frost_q8h14_dev_screen.json").read_text(encoding="utf-8"))
        ref_by_k = {str(r["key"]): str(r["hypothesis"])
                    for r in ref_doc["dev_screen_arms"]["Q8H14_C0A16_N8_16"]["per_clip"]}
        ref_label = "frost_q8h14_dev_screen.json:Q8H14_C0A16_N8_16"
        cfg_name = "q8h14_c0a16_n8_16"
        desc = "Q8/A6 steady + chunk0_lookahead=16 mean-halo + RunningNormalizer(8,16)"
    elif arm == "temp125":
        chunk0_a, norm_q, norm_a, tau = 6, 8, 6, 1.25
        ref_doc = json.loads((ROOT / "results" / "frost_q8h14_temp125_combo_dev_screen.json").read_text(encoding="utf-8"))
        ref_by_k = {str(r["key"]): str(r["hypothesis"])
                    for r in ref_doc["dev_screen_arms"]["Q8A6_TEMP125"]["per_clip"]}
        ref_label = "frost_q8h14_temp125_combo_dev_screen.json:Q8A6_TEMP125"
        cfg_name = "q8a6_temp125_io"
        desc = "Q8/A6 mean-halo + Exp 2C temp(tau=1.25, L19-20) with IOBinding"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    cfg = s3.GeometryConfig(name=cfg_name, role="diagnostic", core_q=8, lookahead=6,
                            halo="mean", description=desc)

    rows_out = []
    first_prev_walls: list[float] = []
    first_comm_walls: list[float] = []
    prev_lags_all: list[float] = []
    steady_prev_lags: list[float] = []
    stable_lags_all: list[float] = []
    steady_stable_lags: list[float] = []
    z1_refine_s_list: list[float] = []
    total_prev_dec_s = total_enc_s = total_dec_s = total_aud_s = 0.0
    exact_vs_ref = 0
    t0_all = time.perf_counter()

    with s3.HeavyLock(verbose=True, max_wait_s=lock_max_wait):
        if tau is None:
            sess = se.build_encoder_session(
                enc_path, lookahead_q=8, threads=2, cache_dir=None,
                verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
            real_sess = sess
        else:
            real_sess = s3p._build_exp2c_session(enc_path, kind="temp", threads=2)
            extra = e2c.temperature_feeds(tau, enabled=True, lookahead_a=6)
            sess = _HideExp2cIOProxy(real_sess, extra)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        enc = e1a.LookaheadEncoder(
            sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
            conv_halo="mean",
            chunk0_lookahead=(chunk0_a if chunk0_a != 6 else None),
            chunk0_conv_halo=("mean" if chunk0_a != 6 else None))
        if tau is not None:
            enc._io_enabled = True  # proxy wraps a real ort.InferenceSession and binds exp2c_* scalars
        try:
            for i, it in enumerate(items, 1):
                k = str(it["key"])
                raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                ad = _AlignedDualStateAdapter(
                    enc, tdt_dec, cfg, raw, segment_id=k,
                    norm_q=norm_q, norm_a=norm_a, chunk0_a=chunk0_a)
                trow = paced.run_paced_utterance(
                    ad, raw, key=k, dataset="dev_screen", config=cfg.name,
                    rate=1.0, feed_ms=100.0, clock=paced.MonotonicClock(),
                    measurement_label="MEASURED",
                    source_dur_s=float(it.get("dur_s") or 0.0),
                    row_id=f"dev_screen:{k}:{cfg.name}")
                ad.restore()
                text = trow["committed_text"]
                if text == ref_by_k[k]:
                    exact_vs_ref += 1

                col = e2e._collapse_fields(ad.chunks, text)
                z1_stock = bool(col["collapse_flagged"])
                ref_s = 0.0
                final_hyp = text
                if z1_stock:
                    u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
                    # For Exp 2C graph, single_shot_timed must disable temp or run stock?
                    # Use disabled-temp bypass when tau is set so EOS verify matches stock offline encoder!
                    if tau is not None:
                        old_extra = sess._extra
                        sess._extra = {
                            k2: np.ascontiguousarray(v2)
                            for k2, v2 in e2c.temperature_feeds(1.0, enabled=False, lookahead_a=6).items()
                        }
                        try:
                            rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
                        finally:
                            sess._extra = old_extra
                    else:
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

                surv = lp.preview_survival(p_evs, ad.tdt.trace)
                rows_out.append({
                    "key": k, "ref": str(it["ref"]), "audio_s": round(aud_s, 4),
                    "hypothesis": text, "final_hyp_with_p3z": final_hyp,
                    "oasr_main": ec.oasr_wer_per_utterance(str(it["ref"]), text),
                    "oasr_p3z": ec.oasr_wer_per_utterance(str(it["ref"]), final_hyp),
                    "base_q8_edits": base_by_k[k],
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
                    print(f"[{arm}] {i}/30 {k} ed={rows_out[-1]['oasr_main']['edits']} "
                          f"p3z={rows_out[-1]['oasr_p3z']['edits']} z1={z1_stock} "
                          f"fp={rows_out[-1]['first_preview_s'] or -1:.3f}s", flush=True)
            io_stats = dict(getattr(enc, "_io_stats", {}) or {})
        finally:
            del enc, tdt_dec, sess, real_sess
            gc.collect()

    refs = [r["ref"] for r in rows_out]
    hyps = [r["hypothesis"] for r in rows_out]
    p3z_hyps = [r["final_hyp_with_p3z"] for r in rows_out]
    oasr_m = ec.oasr_wer(refs, hyps, crosscheck=True)
    oasr_p = ec.oasr_wer(refs, p3z_hyps, crosscheck=True)
    base_ed = [r["base_q8_edits"] for r in rows_out]
    m_ed = [int(u["edits"]) for u in oasr_m["utterances"]]
    p_ed = [int(u["edits"]) for u in oasr_p["utterances"]]
    ref_n = [int(u["N"]) for u in oasr_m["utterances"]]

    tot_ref_s = sum(z1_refine_s_list)
    comp_m = total_enc_s + total_dec_s + total_prev_dec_s
    comp_p = comp_m + tot_ref_s
    surv_pool = dsp._survival_pool(rows_out)
    vis_rev = dsp.visible_revision_metrics(rows_out)
    all_evs = [e for r in rows_out for e in r["preview_events"]]
    pf = sum(max(0, int(e["encoder_end"]) - int(e["encoder_start"])) for e in all_evs)
    nc = sum(max(0, int(e["next_core_end"]) - int(e["next_core_start"])) for e in all_evs)

    peak_rss = round(float(getattr(psutil.Process().memory_info(), "peak_wset",
                                   psutil.Process().memory_info().rss)) / (1024.0 ** 2), 2)
    out_doc = {
        "schema": "frost.step2_fast_paced_check.v1",
        "evidence_label": "MEASURED",
        "arm": arm,
        "config": {"Q": 8, "A": 6, "chunk0_A": chunk0_a, "norm_q": norm_q,
                   "norm_a": norm_a, "halo": "mean", "tau": tau, "use_iobinding": True},
        "io_stats": io_stats,
        "ort_version": ort_ver,
        "threads": 2,
        "locked_eval_run": False,
        "exact_vs_ref": f"{exact_vs_ref}/30",
        "ref_source": ref_label,
        "audio_s": round(total_aud_s, 4),
        "wall_s": round(time.perf_counter() - t0_all, 3),
        "peak_rss_mb": peak_rss,
        "main": {
            "oasr_wer_percent": round(float(oasr_m["pooled_wer_percent"]), 6),
            "edits": int(oasr_m["edits"]), "S": int(oasr_m["S"]), "D": int(oasr_m["D"]), "I": int(oasr_m["I"]),
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, hyps)["pooled_wer_percent"]), 6),
            "whisper_proxy_wer_percent": round(100.0 * sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, hyps)) / sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, hyps)), 6),
            "compute_rtf": round(comp_m / total_aud_s, 6),
            "enc_s": round(total_enc_s, 6), "dec_s": round(total_dec_s, 6),
            "preview_decode_s": round(total_prev_dec_s, 6),
            "bootstrap_vs_q8a6": s2._bootstrap_paired_delta(base_ed, m_ed, ref_n),
            "regressed_clips": [(r["key"], b, c) for r, b, c in zip(rows_out, base_ed, m_ed) if c > b],
        },
        "plus_p3z_stock": {
            "oasr_wer_percent": round(float(oasr_p["pooled_wer_percent"]), 6),
            "edits": int(oasr_p["edits"]), "S": int(oasr_p["S"]), "D": int(oasr_p["D"]), "I": int(oasr_p["I"]),
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, p3z_hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, p3z_hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, p3z_hyps)["pooled_wer_percent"]), 6),
            "whisper_proxy_wer_percent": round(100.0 * sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, p3z_hyps)) / sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, p3z_hyps)), 6),
            "compute_rtf": round(comp_p / total_aud_s, 6),
            "refinement_s": round(tot_ref_s, 6),
            "n_triggered": sum(1 for r in rows_out if r["z1_stock"]),
            "non_flagged_bit_exact": all(r["final_hyp_with_p3z"] == r["hypothesis"] for r in rows_out if not r["z1_stock"]),
            "bootstrap_vs_q8a6": s2._bootstrap_paired_delta(base_ed, p_ed, ref_n),
            "regressed_clips": [(r["key"], b, c) for r, b, c in zip(rows_out, base_ed, p_ed) if c > b],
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
    s3._write_json_atomic(out_path, s3.to_jsonable(out_doc))
    print(f"\n=== [{arm}] PACED DUAL-STATE SUMMARY ({out_path}) ===", flush=True)
    print(f"  exact vs ref : {exact_vs_ref}/30 ({ref_label}) | io_calls={io_stats.get('calls')} peak_rss={peak_rss}MB", flush=True)
    print(f"  main         : OASR={out_doc['main']['oasr_wer_percent']:.4f}% ({oasr_m['edits']}/640) | RTF={out_doc['main']['compute_rtf']:.5f} | reg={out_doc['main']['regressed_clips']}", flush=True)
    print(f"  +P3Z_STOCK   : OASR={out_doc['plus_p3z_stock']['oasr_wer_percent']:.4f}% ({oasr_p['edits']}/640) | RTF={out_doc['plus_p3z_stock']['compute_rtf']:.5f} | trig={out_doc['plus_p3z_stock']['n_triggered']}/30", flush=True)
    lm = out_doc["latency_model_clock"]
    print(f"  Latency      : first_prev={lm['first_preview_p50_s']}/{lm['first_preview_p95_s']}s | prev_steady={lm['preview_lag_steady_p50_s']}/{lm['preview_lag_steady_p95_s']}s | stable_steady={lm['stable_lag_steady_p50_s']}/{lm['stable_lag_steady_p95_s']}s", flush=True)
    print(f"  Preview      : surv={surv_pool['pooled']['survival']:.4f} | cov={pf/nc:.4f} | retract={vis_rev['visible_word_retraction_rate']:.4f}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("n8_16", "temp125"), required=True)
    ap.add_argument("--model-dir", default=r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--lock-max-wait", type=float, default=120.0)
    args = ap.parse_args(argv)
    default_out = {
        "n8_16": ROOT / "results" / "frost_q8h14_n8_16_dual_state_paced_dev_screen.json",
        "temp125": ROOT / "results" / "frost_q8a6_temp125_io_dual_state_paced_dev_screen.json",
    }[args.arm]
    out_path = Path(args.out_json).resolve() if args.out_json else default_out
    return _run_arm(args.arm, Path(args.model_dir).resolve(), Path(args.split_json).resolve(), out_path, args.lock_max_wait)


if __name__ == "__main__":
    raise SystemExit(main())
