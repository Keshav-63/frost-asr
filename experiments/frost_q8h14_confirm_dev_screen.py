#!/usr/bin/env python3
"""Confirm Q8-H14 chunk-0 warm-up + IAR + P3Z on disjoint calib_dev & dev_screen.

Single q=8 encoder session, memory-only graph, HeavyLock, onnxruntime==1.22.0, threads=2.
Strictly NO locked evaluation (Libri90, long27/47, TV, canaries, u24_paced22).
Per-arm checkpointing so zero ORT work is ever lost.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "frost_q8h14_dev_screen.json"
DEFAULT_SAVED_PREVIEW = ROOT / "results" / "frost_q8a6_dual_state_preview.json"
DEFAULT_S2_RAW = ROOT / "results" / "frost_stage2_devl_p3z_dev_screen.raw_cache.json"


def _peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    return round(float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 ** 2), 2)


def _run_stream(encoder, tdt_dec, raw_mel: np.ndarray, ref: str, *,
                norm_q: int, norm_a: int,
                frame_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                collect_join_stats: bool = False) -> dict:
    encoder.reset()
    tdt = se.IncrementalTDT(tdt_dec, collect_join_stats=collect_join_stats)
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(norm_q, norm_a)
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    enc_s = dec_s = 0.0
    chunks_all = []
    join_stats = []
    chunk_meta = []

    def _consume(chs):
        nonlocal dec_s
        for ch in chs:
            fr = ch.frames
            if frame_transform is not None:
                fr = np.ascontiguousarray(frame_transform(fr), dtype=np.float32)
                ch.frames = fr
            t0 = time.perf_counter()
            ch.tokens = tdt.feed(fr)
            dec_s += time.perf_counter() - t0
            lo = int(ch.pos_core)
            hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(ch.core))
            ch.raw_mel_max = float(np.max(raw[:, lo:hi])) if hi > lo else None
            chunks_all.append(ch)
            chunk_meta.append({
                "chunk": int(ch.chunk), "core": int(ch.core), "T_new": int(ch.T_new),
                "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
                "n_tokens": len(ch.tokens), "speech_active": bool(getattr(ch, "speech_active", True)),
            })
            if collect_join_stats:
                js = dict(tdt.last_join_stats or {})
                js["chunk"] = int(ch.chunk)
                js["core"] = int(ch.core)
                join_stats.append(js)

    for pos in range(0, int(raw.shape[1]), 10):
        nrm = norm.update(raw[:, pos:pos + 10])
        if nrm.shape[1]:
            t0 = time.perf_counter()
            chs = encoder.feed_mel(nrm)
            enc_s += time.perf_counter() - t0
            _consume(chs)
    tail = norm.flush()
    if tail.shape[1]:
        t0 = time.perf_counter()
        chs = encoder.feed_mel(tail)
        enc_s += time.perf_counter() - t0
        _consume(chs)
    t0 = time.perf_counter()
    chs = encoder.finish()
    enc_s += time.perf_counter() - t0
    _consume(chs)

    col = e2e._collapse_fields(chunks_all, tdt.text)
    z1_mc4, _ = s2._z1_confirmed_mincore(chunk_meta, min_core=4)
    return {
        "hypothesis": tdt.text,
        "committed_ids": [int(t["token"]) for t in tdt.trace],
        "oasr_wer": ec.oasr_wer_per_utterance(ref, tdt.text),
        "collapse_flagged": bool(col["collapse_flagged"]),
        "z1_mincore4": bool(z1_mc4),
        "empty": bool(col["empty"]),
        "loop_4gram": bool(col["loop_4gram"]),
        "enc_s": round(enc_s, 6),
        "dec_s": round(dec_s, 6),
        "chunks": chunk_meta,
        "join_stats": join_stats if collect_join_stats else None,
    }


def _collect_frames(encoder, raw_mel: np.ndarray, norm_q: int, norm_a: int) -> np.ndarray:
    encoder.reset()
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(norm_q, norm_a)
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    parts = []
    for pos in range(0, int(raw.shape[1]), 10):
        nrm = norm.update(raw[:, pos:pos + 10])
        if nrm.shape[1]:
            for ch in encoder.feed_mel(nrm):
                parts.append(ch.frames)
    tail = norm.flush()
    if tail.shape[1]:
        for ch in encoder.feed_mel(tail):
            parts.append(ch.frames)
    for ch in encoder.finish():
        parts.append(ch.frames)
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def _summarize(arm_id: str, items: Sequence[dict], rows: Sequence[dict], *,
               base_edits: Sequence[int], wn, config_info: dict) -> dict:
    refs = [str(it["ref"]) for it in items]
    hyps = [str(r["hypothesis"]) for r in rows]
    oasr = ec.oasr_wer(refs, hyps, crosscheck=True)
    raw_hf = ec.hf_wer(refs, hyps)
    wp_c = [e1a.wer_counts(r, h, wn) for r, h in zip(refs, hyps)]
    wp_e = sum(int(c["edits"]) for c in wp_c)
    wp_w = sum(int(c["words"]) for c in wp_c)
    cand_ed = [int(u["edits"]) for u in oasr["utterances"]]
    ref_n = [int(u["N"]) for u in oasr["utterances"]]
    aud_s = sum(float(it["raw_mel"].shape[1]) * 0.01 for it in items)
    enc_s = sum(float(r["enc_s"]) for r in rows)
    dec_s = sum(float(r["dec_s"]) for r in rows)
    helped = [(str(it["key"]), int(b), int(c)) for it, b, c in zip(items, base_edits, cand_ed) if c < b]
    hurt = [(str(it["key"]), int(b), int(c)) for it, b, c in zip(items, base_edits, cand_ed) if c > b]
    return {
        "experiment_id": arm_id,
        "evidence_label": "MEASURED",
        "config": config_info,
        "accuracy": {
            "scorer": "official_oasr",
            "edits": int(oasr["edits"]), "S": int(oasr["S"]), "D": int(oasr["D"]), "I": int(oasr["I"]),
            "N": int(oasr["N"]), "wer_percent": round(float(oasr["pooled_wer_percent"]), 6),
            "other_scorers_separate": {
                "raw_hf_wer_percent": round(float(raw_hf["pooled_wer_percent"]), 6),
                "whisper_proxy_wer_percent": round(100.0 * wp_e / wp_w, 6) if wp_w else None,
                "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, hyps)), 6),
                "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, hyps)), 6),
            },
        },
        "paired_vs_base": {
            "net_edits_delta": int(sum(cand_ed) - sum(base_edits)),
            "helped_clips": helped,
            "regressed_clips": hurt,
            "bootstrap": s2._bootstrap_paired_delta(base_edits, cand_ed, ref_n),
        },
        "compute": {
            "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
            "compute_rtf": round((enc_s + dec_s) / aud_s, 6),
            "peak_rss_mb": _peak_rss_mb(),
        },
        "safety": {
            "empty_outputs": sum(1 for r in rows if r["empty"]),
            "loop_4gram": sum(1 for r in rows if r["loop_4gram"]),
            "collapse_rows": sum(1 for r in rows if r["collapse_flagged"]),
            "z1_mincore4_rows": sum(1 for r in rows if r["z1_mincore4"]),
        },
        "per_clip": [
            {"key": str(it["key"]), "base_edits": int(b), "edits": int(c), "delta": int(c - b),
             "z1_stock": bool(r["collapse_flagged"]), "z1_mc4": bool(r["z1_mincore4"]),
             "hypothesis": str(r["hypothesis"])}
            for it, r, b, c in zip(items, rows, base_edits, cand_ed)
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--saved-preview-json", default=str(DEFAULT_SAVED_PREVIEW))
    ap.add_argument("--s2-raw-json", default=str(DEFAULT_S2_RAW))
    ap.add_argument("--lock-max-wait", type=float, default=300.0)
    args = ap.parse_args(argv)

    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    manifest = dsp.load_frozen_split(Path(args.split_json).resolve())
    calib_train = sorted(s3.load_pair_items(manifest["splits"]["calib_train"], role="calib_train"),
                         key=lambda x: str(x["key"]))
    calib_dev = sorted(s3.load_pair_items(manifest["splits"]["calib_dev"], role="calib_dev"),
                       key=lambda x: str(x["key"]))
    dev_screen = sorted(s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen"),
                        key=lambda x: str(x["key"]))
    assert not (set(x["key"] for x in calib_train) & set(x["key"] for x in dev_screen))
    assert not (set(x["key"] for x in calib_dev) & set(x["key"] for x in dev_screen))

    saved_preview = json.loads(Path(args.saved_preview_json).read_text(encoding="utf-8"))
    saved_by_k = {str(r["key"]): r for r in saved_preview["rows"]}
    ds_keys = [str(it["key"]) for it in dev_screen]
    ds_base_edits = [int(saved_by_k[k]["oasr_wer"]["edits"]) for k in ds_keys]

    s2_raw = json.loads(Path(args.s2_raw_json).read_text(encoding="utf-8"))
    wn = e1a.get_whisper_normalizer()
    model_dir = Path(args.model_dir).resolve()
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    out_path = Path(args.out_json).resolve()

    doc = {
        "schema": "frost.q8h14_confirm.v1",
        "ort_version": ort_ver,
        "threads": 2,
        "locked_eval_run": False,
        "dev_screen_arms": {},
        "calib_dev_arms": {},
        "p3c_join_features": {},
        "iar_log": {},
    }
    t0_all = time.perf_counter()

    def _save():
        doc["wall_s"] = round(time.perf_counter() - t0_all, 3)
        doc["peak_rss_mb"] = _peak_rss_mb()
        s3._write_json_atomic(out_path, s3.to_jsonable(doc))

    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        sess = se.build_encoder_session(
            enc_path, lookahead_q=8, threads=2, cache_dir=None,
            verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        try:
            # 1. Baseline Q8/A6 on BOTH calib_dev (10) and dev_screen (30) WITH join stats!
            enc_base = se.StatefulParakeetEncoder(
                sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True, conv_halo="mean")
            cd_base_rows = [_run_stream(enc_base, tdt_dec, it["raw_mel"], str(it["ref"]),
                                        norm_q=8, norm_a=6, collect_join_stats=True) for it in calib_dev]
            cd_base_edits = [int(r["oasr_wer"]["edits"]) for r in cd_base_rows]
            doc["calib_dev_arms"]["Q8A6_BASE"] = _summarize(
                "Q8A6_BASE", calib_dev, cd_base_rows, base_edits=cd_base_edits, wn=wn,
                config_info={"Q": 8, "A": 6, "chunk0_A": 6, "halo": "mean", "norm": "8/6"})
            print(f"[confirm] calib_dev Q8A6_BASE      OASR={doc['calib_dev_arms']['Q8A6_BASE']['accuracy']['wer_percent']:.4f}% ({sum(cd_base_edits)} ed)", flush=True)

            ds_base_rows = [_run_stream(enc_base, tdt_dec, it["raw_mel"], str(it["ref"]),
                                        norm_q=8, norm_a=6, collect_join_stats=True) for it in dev_screen]
            doc["dev_screen_arms"]["Q8A6_BASE"] = _summarize(
                "Q8A6_BASE", dev_screen, ds_base_rows, base_edits=ds_base_edits, wn=wn,
                config_info={"Q": 8, "A": 6, "chunk0_A": 6, "halo": "mean", "norm": "8/6"})
            # Single-shot utterance-norm on calib_dev (disjoint P3C tuning!)
            cd_p3c = []
            for it, r in zip(calib_dev, cd_base_rows):
                u_mel = np.ascontiguousarray(se.normalize_utterance_raw(np.asarray(it["raw_mel"], dtype=np.float32)), dtype=np.float32)
                u_fr = se.single_shot_encode(sess, u_mel)
                u_txt, _, _ = se.batch_tdt(tdt_dec, u_fr, return_trace=True)
                cd_p3c.append({
                    "key": str(it["key"]), "ref": str(it["ref"]), "hypothesis": str(r["hypothesis"]),
                    "oasr_edits": int(r["oasr_wer"]["edits"]),
                    "audio_s": round(float(it["raw_mel"].shape[1]) * 0.01, 4),
                    "collapse_flagged": bool(r["collapse_flagged"]),
                    "join_stats": r["join_stats"], "chunks": r["chunks"],
                    "offline_utt_edits": int(ec.oasr_wer_per_utterance(str(it["ref"]), str(u_txt))["edits"]),
                    "offline_utt_hyp": str(u_txt),
                })
            ds_p3c = [{
                "key": str(it["key"]), "ref": str(it["ref"]), "hypothesis": str(r["hypothesis"]),
                "oasr_edits": int(r["oasr_wer"]["edits"]),
                "audio_s": round(float(it["raw_mel"].shape[1]) * 0.01, 4),
                "collapse_flagged": bool(r["collapse_flagged"]),
                "join_stats": r["join_stats"], "chunks": r["chunks"],
            } for it, r in zip(dev_screen, ds_base_rows)]
            doc["p3c_join_features"] = {"calib_dev": cd_p3c, "dev_screen": ds_p3c}
            doc["calib_dev_arms"]["OFFLINE_UTT"] = {
                "edits": sum(x["offline_utt_edits"] for x in cd_p3c),
                "n_clips": len(cd_p3c),
            }
            _save()

            # 2. Sweep chunk-0 warm-up A0 in {10, 12, 16, 20} (norm 8/6) on BOTH calib_dev and dev_screen!
            #    Note: c0_A=10 (+0.32s TTFT), 12 (+0.48s), 16 (+0.80s), 20 (+1.12s); steady ALWAYS Q8/A6!
            for c0_a, nq, na, nm in [
                (10, 8, 6, "Q8H14_C0A10_N8_6"),
                (12, 8, 6, "Q8H14_C0A12_N8_6"),
                (16, 8, 6, "Q8H14_C0A16_N8_6"),
                (16, 8, 16, "Q8H14_C0A16_N8_16"),
                (20, 8, 6, "Q8H14_C0A20_N8_6"),
            ]:
                enc = se.StatefulParakeetEncoder(
                    sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                    mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                    conv_halo="mean", chunk0_lookahead=c0_a, chunk0_conv_halo="mean")
                # Check disjoint calib_dev FIRST (out-of-sample sanity!)
                cd_r = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=nq, norm_a=na) for it in calib_dev]
                doc["calib_dev_arms"][nm] = _summarize(
                    nm, calib_dev, cd_r, base_edits=cd_base_edits, wn=wn,
                    config_info={"Q": 8, "A": 6, "chunk0_A": c0_a, "halo": "mean", "norm": f"{nq}/{na}"})
                # Now dev_screen
                ds_r = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=nq, norm_a=na,
                                    collect_join_stats=(nm == "Q8H14_C0A16_N8_6")) for it in dev_screen]
                doc["dev_screen_arms"][nm] = _summarize(
                    nm, dev_screen, ds_r, base_edits=ds_base_edits, wn=wn,
                    config_info={"Q": 8, "A": 6, "chunk0_A": c0_a, "halo": "mean", "norm": f"{nq}/{na}"})
                # Also compose Q8-H14 + P3Z_STOCK (single_shot_utt from Stage 2 cache!)
                z_hyps = [s2_raw["p3b_utt_rep1"][str(it["key"])]["text"] if r["collapse_flagged"] else r["hypothesis"]
                          for it, r in zip(dev_screen, ds_r)]
                z_rows = [{**r, "hypothesis": h, "oasr_wer": ec.oasr_wer_per_utterance(str(it["ref"]), h)}
                          for it, r, h in zip(dev_screen, ds_r, z_hyps)]
                doc["dev_screen_arms"][f"{nm}_PLUS_P3Z_STOCK"] = _summarize(
                    f"{nm}_PLUS_P3Z_STOCK", dev_screen, z_rows, base_edits=ds_base_edits, wn=wn,
                    config_info={"base": nm, "eos_verify": "z1_stock_single_shot_utt"})
                print(f"[confirm] {nm:20s} | calib_dev={doc['calib_dev_arms'][nm]['accuracy']['wer_percent']:6.3f}% "
                      f"({doc['calib_dev_arms'][nm]['accuracy']['edits']:2d}, d={doc['calib_dev_arms'][nm]['paired_vs_base']['net_edits_delta']:+2d}) "
                      f"| dev_screen={doc['dev_screen_arms'][nm]['accuracy']['wer_percent']:6.3f}% "
                      f"({doc['dev_screen_arms'][nm]['accuracy']['edits']:2d}/640, Z1={doc['dev_screen_arms'][nm]['safety']['collapse_rows']}) "
                      f"| +P3Z={doc['dev_screen_arms'][f'{nm}_PLUS_P3Z_STOCK']['accuracy']['wer_percent']:6.3f}% "
                      f"({doc['dev_screen_arms'][f'{nm}_PLUS_P3Z_STOCK']['accuracy']['edits']:2d}/640)", flush=True)
                _save()

            # 3. Compose Q8H14_C0A16_N8_6 + IAR (fit strictly on calib_train, lam tuned on calib_dev!)
            enc_h14 = se.StatefulParakeetEncoder(
                sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                conv_halo="mean", chunk0_lookahead=16, chunk0_conv_halo="mean")
            xs, ys = [], []
            for it in calib_train:
                raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                x = _collect_frames(enc_h14, raw, 8, 6)
                y = se.single_shot_encode(sess, e2e.normalized_running_mel(raw, 8, 6))
                m = min(len(x), len(y))
                xs.append(x[:m])
                ys.append(y[:m])
            X = np.concatenate(xs, axis=0).astype(np.float64)
            Y = np.concatenate(ys, axis=0).astype(np.float64)
            mx, my = X.mean(axis=0), Y.mean(axis=0)
            Xc, D = X - mx, (Y - my) - (X - mx)
            G, R = Xc.T @ Xc, Xc.T @ D
            eye = np.eye(G.shape[0], dtype=np.float64)
            cd_refs = [str(it["ref"]) for it in calib_dev]
            cd_fr = [_collect_frames(enc_h14, it["raw_mel"], 8, 6) for it in calib_dev]
            best_lam, best_W, best_w = None, None, 1e9
            lam_scores = {}
            for lam in (10.0, 50.0, 100.0, 500.0, 2000.0):
                Wd = np.linalg.solve(G + lam * eye, R)
                W = (eye + Wd).astype(np.float32)
                b = (my - mx @ (eye + Wd)).astype(np.float32)
                hs = []
                for fr in cd_fr:
                    td = se.IncrementalTDT(tdt_dec, collect_join_stats=False)
                    td.feed(np.ascontiguousarray(fr @ W + b, dtype=np.float32))
                    hs.append(td.text)
                w = float(ec.oasr_wer(cd_refs, hs)["pooled_wer_percent"])
                lam_scores[str(lam)] = round(w, 4)
                if w < best_w:
                    best_w, best_lam, best_W = w, lam, (W, b)
            Wb, bb = best_W
            doc["iar_log"] = {"n_train_clips": len(calib_train), "n_train_frames": int(len(X)),
                              "calib_dev_scores": lam_scores, "selected_lambda": best_lam}
            ds_iar = [_run_stream(enc_h14, tdt_dec, it["raw_mel"], str(it["ref"]),
                                  norm_q=8, norm_a=6, frame_transform=lambda f, W=Wb, b=bb: f @ W + b)
                      for it in dev_screen]
            doc["dev_screen_arms"]["Q8H14_C0A16_PLUS_IAR"] = _summarize(
                "Q8H14_C0A16_PLUS_IAR", dev_screen, ds_iar, base_edits=ds_base_edits, wn=wn,
                config_info={"base": "Q8H14_C0A16_N8_6", "iar_lambda": best_lam, "fit_split": "calib_train_20"})
            cd_iar = [_run_stream(enc_h14, tdt_dec, it["raw_mel"], str(it["ref"]),
                                  norm_q=8, norm_a=6, frame_transform=lambda f, W=Wb, b=bb: f @ W + b)
                      for it in calib_dev]
            doc["calib_dev_arms"]["Q8H14_C0A16_PLUS_IAR"] = _summarize(
                "Q8H14_C0A16_PLUS_IAR", calib_dev, cd_iar, base_edits=cd_base_edits, wn=wn,
                config_info={"base": "Q8H14_C0A16_N8_6", "iar_lambda": best_lam})
            print(f"[confirm] Q8H14_C0A16+IAR(lam={best_lam}) | calib_dev={doc['calib_dev_arms']['Q8H14_C0A16_PLUS_IAR']['accuracy']['wer_percent']:.3f}% "
                  f"| dev_screen={doc['dev_screen_arms']['Q8H14_C0A16_PLUS_IAR']['accuracy']['wer_percent']:.3f}% "
                  f"({doc['dev_screen_arms']['Q8H14_C0A16_PLUS_IAR']['accuracy']['edits']}/640)", flush=True)
            _save()
        finally:
            del tdt_dec, sess
            gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
