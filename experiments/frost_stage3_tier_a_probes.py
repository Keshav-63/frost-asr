#!/usr/bin/env python3
"""Stage-3 Tier-A Q8/A6 onset, halo/window, IAR/offset, and Exp 2C probes.

Strict split discipline (wave17_splits.json):
- Parameters (IAR, mean-offset) fit ONLY on disjoint calib_train (20 clips).
- Hyperparameters (IAR lambda, Exp 2C lambda/tau) tuned ONLY on disjoint calib_dev (10 clips).
- All winning configs evaluated FROZEN on dev_screen (30 clips).
- NO locked evaluation (Libri90, long27/47, TV, canaries, u24_paced22).
- Single frozen parakeet-tdt-0.6b-v2 INT8, onnxruntime==1.22.0, threads=2, HeavyLock,
  memory-only graphs (no --cache-dir).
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
from experiments import exp2c_future_mass as e2c  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402
from frost.stream.dual_state_live import DualStateEventStream  # noqa: E402

DEFAULT_OUT = ROOT / "results" / "frost_stage3_tier_a_dev_screen.json"
DEFAULT_SAVED_PREVIEW = ROOT / "results" / "frost_q8a6_dual_state_preview.json"
EXPECTED_DEV_SCREEN_SHA256 = "75948128f2c6c49507d9f7f481e41bea34983e6a24c0ff6b4fba1e514fe05183"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    return round(float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 ** 2), 2)


def _bootstrap_paired_delta(base_edits: Sequence[int], cand_edits: Sequence[int],
                            ref_words: Sequence[int], *, n_boot: int = 10000,
                            seed: int = 20261229) -> dict:
    b = np.asarray(base_edits, dtype=np.float64)
    c = np.asarray(cand_edits, dtype=np.float64)
    n = np.asarray(ref_words, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(b), size=(n_boot, len(b)))
    diff = 100.0 * (c[idx].sum(axis=1) - b[idx].sum(axis=1)) / n[idx].sum(axis=1)
    p_two = min(1.0, float(2.0 * min(np.mean(diff >= 0.0), np.mean(diff <= 0.0))))
    obs = 100.0 * (c.sum() - b.sum()) / n.sum()
    return {
        "observed_delta_pp": round(float(obs), 5),
        "ci95_low_pp": round(float(np.percentile(diff, 2.5)), 5),
        "ci95_high_pp": round(float(np.percentile(diff, 97.5)), 5),
        "p_two_sided_bootstrap": round(p_two, 6),
    }


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, mx = {}, 0.0
    for i, (k, p) in enumerate(items):
        mx = max(mx, min(1.0, p * (m - i)))
        out[k] = round(float(mx), 6)
    return out


def _run_stream(encoder, tdt_dec, raw_mel: np.ndarray, ref: str, *,
                norm_q: int, norm_a: int,
                frame_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                extra_feed_fn: Optional[Callable[[int], dict]] = None,
                collect_join_stats: bool = False) -> dict:
    """Run one streaming utterance; optionally transform encoder output frames or inject extra feeds."""
    encoder.reset()
    tdt = se.IncrementalTDT(tdt_dec, collect_join_stats=collect_join_stats)
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(norm_q, norm_a)
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    enc_s = dec_s = 0.0
    chunks_all = []
    chunk_join_stats = []
    # Optional hook for Exp 2C scalar feeds
    orig_session_run = None
    if extra_feed_fn is not None:
        orig_session = encoder.session

        class _ProxySession:
            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

            def run(self, out_names, feeds):
                f = dict(feeds)
                f.update(extra_feed_fn(int(encoder.n_chunks)))
                return self._real.run(out_names, f)

        encoder.session = _ProxySession(orig_session)
        # Force plain session.run (IOBinding doesn't know Exp 2C inputs)
        orig_io = encoder._io_enabled
        encoder._io_enabled = False
    try:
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
                if collect_join_stats:
                    js = dict(tdt.last_join_stats or {})
                    js["chunk"] = int(ch.chunk)
                    js["core"] = int(ch.core)
                    chunk_join_stats.append(js)
                lo = int(ch.pos_core)
                hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(ch.core))
                ch.raw_mel_max = float(np.max(raw[:, lo:hi])) if hi > lo else None
                chunks_all.append(ch)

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
    finally:
        if extra_feed_fn is not None:
            encoder.session = orig_session
            encoder._io_enabled = orig_io

    collapse = e2e._collapse_fields(chunks_all, tdt.text)
    return {
        "hypothesis": tdt.text,
        "oasr_wer": ec.oasr_wer_per_utterance(ref, tdt.text),
        "collapse_flagged": bool(collapse["collapse_flagged"]),
        "empty": bool(collapse["empty"]),
        "loop_4gram": bool(collapse["loop_4gram"]),
        "enc_s": round(enc_s, 6),
        "dec_s": round(dec_s, 6),
        "n_chunks": len(chunks_all),
        "n_frames": sum(int(c.core) for c in chunks_all),
        "join_stats": chunk_join_stats if collect_join_stats else None,
        "chunks": [{"chunk": int(c.chunk), "core": int(c.core), "n_tokens": len(c.tokens)} for c in chunks_all] if collect_join_stats else None,
    }


def _collect_q8_frames(encoder, raw_mel: np.ndarray) -> np.ndarray:
    encoder.reset()
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(8, 6)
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


def _eval_arm(arm_id: str, items: Sequence[dict], rows: Sequence[dict], *,
              base_edits: Sequence[int], base_refs: Sequence[str], wn,
              total_audio_s: float, config_info: dict) -> dict:
    hyps = [str(r["hypothesis"]) for r in rows]
    oasr = ec.oasr_wer(base_refs, hyps, crosscheck=True)
    raw_hf = ec.hf_wer(base_refs, hyps)
    wp_counts = [e1a.wer_counts(r, h, wn) for r, h in zip(base_refs, hyps)]
    wp_e = sum(int(c["edits"]) for c in wp_counts)
    wp_w = sum(int(c["words"]) for c in wp_counts)
    cand_ed = [int(u["edits"]) for u in oasr["utterances"]]
    ref_n = [int(u["N"]) for u in oasr["utterances"]]
    enc_s = sum(float(r["enc_s"]) for r in rows)
    dec_s = sum(float(r["dec_s"]) for r in rows)
    rtf = (enc_s + dec_s) / total_audio_s
    helped = [(str(it["key"]), int(b), int(c)) for it, b, c in zip(items, base_edits, cand_ed) if c < b]
    hurt = [(str(it["key"]), int(b), int(c)) for it, b, c in zip(items, base_edits, cand_ed) if c > b]
    return {
        "experiment_id": arm_id,
        "evidence_label": "MEASURED",
        "config": config_info,
        "accuracy": {
            "scorer": "official_oasr",
            "edits": int(oasr["edits"]),
            "S": int(oasr["S"]), "D": int(oasr["D"]), "I": int(oasr["I"]),
            "N": int(oasr["N"]),
            "wer_percent": round(float(oasr["pooled_wer_percent"]), 6),
            "other_scorers_separate": {
                "raw_hf_wer_percent": round(float(raw_hf["pooled_wer_percent"]), 6),
                "whisper_proxy_wer_percent": round(100.0 * wp_e / wp_w, 6),
                "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(base_refs, hyps)), 6),
                "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(base_refs, hyps)), 6),
            },
        },
        "paired_vs_q8a6_base": {
            "net_edits_delta": int(sum(cand_ed) - sum(base_edits)),
            "helped_clips": helped,
            "regressed_clips": hurt,
            "bootstrap": _bootstrap_paired_delta(base_edits, cand_ed, ref_n),
        },
        "compute": {
            "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
            "compute_rtf": round(rtf, 6), "peak_rss_mb": _peak_rss_mb(),
        },
        "safety": {
            "empty_outputs": sum(1 for r in rows if r["empty"]),
            "loop_4gram": sum(1 for r in rows if r["loop_4gram"]),
            "collapse_rows": sum(1 for r in rows if r["collapse_flagged"]),
        },
        "per_clip": [
            {"key": str(it["key"]), "base_edits": int(b), "edits": int(c), "delta": int(c - b)}
            for it, b, c in zip(items, base_edits, cand_ed)
        ],
    }


def _build_exp2c_session(enc_path: Path, *, kind: str, threads: int = 2):
    """Build an in-memory Q=8 encoder session patched with Exp 2C transform."""
    import onnx

    opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
    model_raw, extras = se._build_patched_encoder_bundle(
        enc_path, lookahead_q=8, cache_dir=None, verbose=False,
        check=True, graph_opts=opts, direct_path=True)
    model = onnx.load_from_string(model_raw) if isinstance(model_raw, (bytes, bytearray)) else model_raw
    del model_raw
    gc.collect()
    if kind == "tail4":
        e2c.apply_tail4_logit_penalty(model, lookahead_a=6, layers=range(18, 24), check=True)
    elif kind == "temp":
        e2c.apply_late_softmax_temperature(model, lookahead_a=6, layers=(19, 20), check=True)
    else:
        raise ValueError(kind)
    raw_bytes = model.SerializeToString()
    del model
    gc.collect()
    sess = se.create_ort_session(raw_bytes, threads=threads, arena=True)
    del raw_bytes
    gc.collect()
    cache = None
    if extras.get("linpos_params") is not None:
        buf, params = extras["linpos_params"]
        pm = se._build_linpos_prefix_model(buf, params, pretranspose=("linpos_pt" in opts))
        cache = se.LinPosCache(pm.SerializeToString(), threads=threads, pin_base=32,
                               pin_mod=8, pretranspose=("linpos_pt" in opts))
        del pm, buf, params
        gc.collect()
    sess._frost_core_q = 8
    sess._frost_graph_opts = opts
    sess._frost_linpos_cache = cache
    return sess


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--saved-preview-json", default=str(DEFAULT_SAVED_PREVIEW))
    ap.add_argument("--lock-max-wait", type=float, default=300.0)
    ap.add_argument("--include-exp2c", action="store_true", default=True)
    ap.add_argument("--include-geom-diag", action="store_true", default=True)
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
    ds_keys = [str(it["key"]) for it in dev_screen]
    # Assert disjointness
    assert not (set(x["key"] for x in calib_train) & set(ds_keys))
    assert not (set(x["key"] for x in calib_dev) & set(ds_keys))
    assert not (set(x["key"] for x in calib_train) & set(x["key"] for x in calib_dev))

    saved_preview = json.loads(Path(args.saved_preview_json).read_text(encoding="utf-8"))
    saved_by_k = {str(r["key"]): r for r in saved_preview["rows"]}
    base_refs = [str(it["ref"]) for it in dev_screen]
    base_edits = [int(saved_by_k[k]["oasr_wer"]["edits"]) for k in ds_keys]
    total_audio_s = sum(float(it["raw_mel"].shape[1]) * 0.01 for it in dev_screen)
    wn = e1a.get_whisper_normalizer()

    model_dir = Path(args.model_dir).resolve()
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    guard = s3.EncoderSessionGuard()
    arms: dict[str, dict] = {}
    calib_logs: dict = {}
    t0_all = time.perf_counter()

    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        # ------------------------------------------------------------------
        # PHASE 1: q=8 stock graph (Q8-H14, tailgate, W96, IAR/offset, Q8/A8)
        # ------------------------------------------------------------------
        with guard.acquire("stage3_q8_probes"):
            sess = se.build_encoder_session(
                enc_path, lookahead_q=8, threads=2, cache_dir=None,
                verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
            tdt_dec = se.TDTDecoder(model_dir, threads=2)
            try:
                # 1A. Q8-H14 chunk-0 A16+mean -> steady Q8/A6+mean (aligned 8/6 norm vs 8/16 norm)
                for nm, c0_a, nq, na in [
                    ("Q8H14_C0A16_NORM8_6", 16, 8, 6),
                    ("Q8H14_C0A16_NORM8_16", 16, 8, 16),
                    ("Q8H14_C0A24_NORM8_6", 24, 8, 6),
                ]:
                    enc = se.StatefulParakeetEncoder(
                        sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                        conv_halo="mean", chunk0_lookahead=c0_a, chunk0_conv_halo="mean")
                    rows = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=nq, norm_a=na)
                            for it in dev_screen]
                    arms[nm] = _eval_arm(nm, dev_screen, rows, base_edits=base_edits, base_refs=base_refs,
                                         wn=wn, total_audio_s=total_audio_s,
                                         config_info={"Q": 8, "A": 6, "chunk0_A": c0_a, "halo": "mean",
                                                      "norm": f"{nq}/{na}", "L": 128, "W": 128})
                    print(f"[stage3] {nm:24s} OASR={arms[nm]['accuracy']['wer_percent']:.4f}% "
                          f"({arms[nm]['accuracy']['edits']}/640) RTF={arms[nm]['compute']['compute_rtf']:.4f} "
                          f"Z1={arms[nm]['safety']['collapse_rows']}", flush=True)

                # 1B. mean_tailgate (W128 and W96)
                for nm, lw in [("Q8A6_TAILGATE_W128", 128), ("Q8A6_TAILGATE_W96", 96)]:
                    enc = se.StatefulParakeetEncoder(
                        sess, core_q=8, lookahead=6, left_cache=lw, cache_window=lw,
                        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                        conv_halo="mean_tailgate")
                    rows = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=8, norm_a=6)
                            for it in dev_screen]
                    arms[nm] = _eval_arm(nm, dev_screen, rows, base_edits=base_edits, base_refs=base_refs,
                                         wn=wn, total_audio_s=total_audio_s,
                                         config_info={"Q": 8, "A": 6, "halo": "mean_tailgate", "L": lw, "W": lw})
                    print(f"[stage3] {nm:24s} OASR={arms[nm]['accuracy']['wer_percent']:.4f}% "
                          f"({arms[nm]['accuracy']['edits']}/640) RTF={arms[nm]['compute']['compute_rtf']:.4f} "
                          f"Z1={arms[nm]['safety']['collapse_rows']}", flush=True)

                # 1C. Geometry diagnostic Q8/A8 (E=16)
                if args.include_geom_diag:
                    enc = se.StatefulParakeetEncoder(
                        sess, core_q=8, lookahead=8, left_cache=128, cache_window=128,
                        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                        conv_halo="mean")
                    rows = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=8, norm_a=8)
                            for it in dev_screen]
                    arms["Q8A8_MEAN_DIAG"] = _eval_arm(
                        "Q8A8_MEAN_DIAG", dev_screen, rows, base_edits=base_edits, base_refs=base_refs,
                        wn=wn, total_audio_s=total_audio_s,
                        config_info={"Q": 8, "A": 8, "E": 16, "halo": "mean", "L": 128, "W": 128})
                    print(f"[stage3] {'Q8A8_MEAN_DIAG':24s} OASR={arms['Q8A8_MEAN_DIAG']['accuracy']['wer_percent']:.4f}% "
                          f"({arms['Q8A8_MEAN_DIAG']['accuracy']['edits']}/640) RTF={arms['Q8A8_MEAN_DIAG']['compute']['compute_rtf']:.4f}", flush=True)

                # 1D. Mean-offset (1024 floats) & Identity-Anchored Ridge (IAR) fit strictly on calib_train (20)
                print(f"[stage3] fitting mean-offset + IAR on disjoint calib_train ({len(calib_train)} clips)...", flush=True)
                enc_std = se.StatefulParakeetEncoder(
                    sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                    mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                    conv_halo="mean")
                xs, ys = [], []
                for it in calib_train:
                    raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                    x = _collect_q8_frames(enc_std, raw)
                    y = se.single_shot_encode(sess, e2e.normalized_running_mel(raw, 8, 6))
                    m = min(len(x), len(y))
                    xs.append(x[:m])
                    ys.append(y[:m])
                X = np.concatenate(xs, axis=0).astype(np.float64)
                Y = np.concatenate(ys, axis=0).astype(np.float64)
                mx = X.mean(axis=0)
                my = Y.mean(axis=0)
                offset_vec = (my - mx).astype(np.float32)

                # Free-running eval of zero-matmul mean-offset on dev_screen
                rows_off = [_run_stream(enc_std, tdt_dec, it["raw_mel"], str(it["ref"]),
                                        norm_q=8, norm_a=6,
                                        frame_transform=lambda f, b=offset_vec: f + b)
                            for it in dev_screen]
                arms["Q8A6_MEAN_OFFSET_1024"] = _eval_arm(
                    "Q8A6_MEAN_OFFSET_1024", dev_screen, rows_off, base_edits=base_edits, base_refs=base_refs,
                    wn=wn, total_audio_s=total_audio_s,
                    config_info={"Q": 8, "A": 6, "halo": "mean", "params": 1024, "fit_split": "calib_train_20"})
                print(f"[stage3] {'Q8A6_MEAN_OFFSET_1024':24s} OASR={arms['Q8A6_MEAN_OFFSET_1024']['accuracy']['wer_percent']:.4f}% "
                      f"({arms['Q8A6_MEAN_OFFSET_1024']['accuracy']['edits']}/640)", flush=True)

                # IAR: min ||(Xc W_delta) - (Yc - Xc)||^2 + lam ||W_delta||^2 -> W = I + (Xc^T Xc + lam I)^-1 Xc^T D
                Xc = X - mx
                D = (Y - my) - Xc
                G = Xc.T @ Xc
                R = Xc.T @ D
                lambdas = (10.0, 50.0, 100.0, 500.0, 2000.0, 10000.0)
                dev_refs = [str(it["ref"]) for it in calib_dev]
                lam_scores = {}
                best_lam = None
                best_W = None
                best_wer = 1e9
                eye = np.eye(G.shape[0], dtype=np.float64)
                # Baseline calib_dev (with join stats for Stage-4 P3C!)
                cdev_base = [_run_stream(enc_std, tdt_dec, it["raw_mel"], str(it["ref"]),
                                         norm_q=8, norm_a=6, collect_join_stats=True)
                             for it in calib_dev]
                dev_screen_js = [_run_stream(enc_std, tdt_dec, it["raw_mel"], str(it["ref"]),
                                             norm_q=8, norm_a=6, collect_join_stats=True)
                                 for it in dev_screen]
                calib_logs["p3c_join_features"] = {
                    "calib_dev": [{"key": str(it["key"]), "ref": str(it["ref"]),
                                   "hypothesis": r["hypothesis"], "oasr_edits": int(r["oasr_wer"]["edits"]),
                                   "audio_s": round(float(it["raw_mel"].shape[1]) * 0.01, 4),
                                   "collapse_flagged": bool(r["collapse_flagged"]),
                                   "join_stats": r["join_stats"], "chunks": r["chunks"]}
                                  for it, r in zip(calib_dev, cdev_base)],
                    "dev_screen": [{"key": str(it["key"]), "ref": str(it["ref"]),
                                    "hypothesis": r["hypothesis"], "oasr_edits": int(r["oasr_wer"]["edits"]),
                                    "audio_s": round(float(it["raw_mel"].shape[1]) * 0.01, 4),
                                    "collapse_flagged": bool(r["collapse_flagged"]),
                                    "join_stats": r["join_stats"], "chunks": r["chunks"]}
                                   for it, r in zip(dev_screen, dev_screen_js)],
                }
                # Also evaluate calib_dev single_shot_encode (utterance norm) so P3C can tune threshold disjointly!
                for rec_cd, it in zip(calib_logs["p3c_join_features"]["calib_dev"], calib_dev):
                    u_mel = np.ascontiguousarray(se.normalize_utterance_raw(np.asarray(it["raw_mel"], dtype=np.float32)), dtype=np.float32)
                    u_fr = se.single_shot_encode(sess, u_mel)
                    u_txt, _, _ = se.batch_tdt(tdt_dec, u_fr, return_trace=True)
                    rec_cd["offline_utt_edits"] = int(ec.oasr_wer_per_utterance(str(it["ref"]), str(u_txt))["edits"])
                    rec_cd["offline_utt_hyp"] = str(u_txt)
                cdev_base_wer = ec.oasr_wer(dev_refs, [r["hypothesis"] for r in cdev_base])["pooled_wer_percent"]
                lam_scores["base"] = round(float(cdev_base_wer), 4)
                # Cache calib_dev frames for fast lambda tuning (no extra encoder passes!)
                cdev_frames = [_collect_q8_frames(enc_std, it["raw_mel"]) for it in calib_dev]
                for lam in lambdas:
                    W_d = np.linalg.solve(G + lam * eye, R)
                    W = (eye + W_d).astype(np.float32)
                    b = (my - mx @ (eye + W_d)).astype(np.float32)
                    hyps_d = []
                    for fr in cdev_frames:
                        tdt_d = se.IncrementalTDT(tdt_dec, collect_join_stats=False)
                        tdt_d.feed(np.ascontiguousarray(fr @ W + b, dtype=np.float32))
                        hyps_d.append(tdt_d.text)
                    w = float(ec.oasr_wer(dev_refs, hyps_d)["pooled_wer_percent"])
                    lam_scores[str(lam)] = round(w, 4)
                    if w < best_wer:
                        best_wer = w
                        best_lam = lam
                        best_W = (W, b)
                calib_logs["iar"] = {"n_train_clips": len(calib_train), "n_train_frames": int(len(X)),
                                     "offset_l2": round(float(np.linalg.norm(offset_vec)), 4),
                                     "calib_dev_oasr_by_lambda": lam_scores, "selected_lambda": best_lam}
                print(f"[stage3] IAR calib_dev={lam_scores} -> selected lam={best_lam}", flush=True)
                Wb, bb = best_W
                rows_iar = [_run_stream(enc_std, tdt_dec, it["raw_mel"], str(it["ref"]),
                                        norm_q=8, norm_a=6,
                                        frame_transform=lambda f, W=Wb, b=bb: f @ W + b)
                            for it in dev_screen]
                arms["Q8A6_IAR_RIDGE"] = _eval_arm(
                    "Q8A6_IAR_RIDGE", dev_screen, rows_iar, base_edits=base_edits, base_refs=base_refs,
                    wn=wn, total_audio_s=total_audio_s,
                    config_info={"Q": 8, "A": 6, "halo": "mean", "selected_lambda": best_lam,
                                 "fit_split": "calib_train_20", "tune_split": "calib_dev_10"})
                print(f"[stage3] {'Q8A6_IAR_RIDGE':24s} OASR={arms['Q8A6_IAR_RIDGE']['accuracy']['wer_percent']:.4f}% "
                      f"({arms['Q8A6_IAR_RIDGE']['accuracy']['edits']}/640)", flush=True)
                del enc_std, X, Y, Xc, D, G, R, cdev_frames
            finally:
                del tdt_dec, sess
                gc.collect()

        # ------------------------------------------------------------------
        # PHASE 2: Q10/A6 (E=16) geometry diagnostic
        # ------------------------------------------------------------------
        if args.include_geom_diag:
            with guard.acquire("stage3_q10a6_diag"):
                sess = se.build_encoder_session(
                    enc_path, lookahead_q=10, threads=2, cache_dir=None,
                    verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
                tdt_dec = se.TDTDecoder(model_dir, threads=2)
                try:
                    enc = se.StatefulParakeetEncoder(
                        sess, core_q=10, lookahead=6, left_cache=128, cache_window=128,
                        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
                        conv_halo="mean")
                    rows = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]), norm_q=10, norm_a=6)
                            for it in dev_screen]
                    arms["Q10A6_MEAN_DIAG"] = _eval_arm(
                        "Q10A6_MEAN_DIAG", dev_screen, rows, base_edits=base_edits, base_refs=base_refs,
                        wn=wn, total_audio_s=total_audio_s,
                        config_info={"Q": 10, "A": 6, "E": 16, "halo": "mean", "L": 128, "W": 128})
                    print(f"[stage3] {'Q10A6_MEAN_DIAG':24s} OASR={arms['Q10A6_MEAN_DIAG']['accuracy']['wer_percent']:.4f}% "
                          f"({arms['Q10A6_MEAN_DIAG']['accuracy']['edits']}/640) RTF={arms['Q10A6_MEAN_DIAG']['compute']['compute_rtf']:.4f}", flush=True)
                finally:
                    del tdt_dec, sess
                    gc.collect()

        # ------------------------------------------------------------------
        # PHASE 3: Exp 2C tail-4 logit penalty (L18-23) & late-layer temp (L19-20)
        # Tune strictly on calib_dev (10 clips), eval frozen winner on dev_screen
        # ------------------------------------------------------------------
        if args.include_exp2c:
            dev_refs = [str(it["ref"]) for it in calib_dev]
            for kind, grid, nm in [
                ("tail4", (0.5, 1.0, 2.0, 4.0), "Q8A6_EXP2C_TAIL4_L18_23"),
                ("temp", (1.1, 1.25, 1.5), "Q8A6_EXP2C_TEMP_L19_20"),
            ]:
                with guard.acquire(f"stage3_exp2c_{kind}"):
                    sess = _build_exp2c_session(enc_path, kind=kind, threads=2)
                    tdt_dec = se.TDTDecoder(model_dir, threads=2)
                    try:
                        enc = se.StatefulParakeetEncoder(
                            sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=False,
                            conv_halo="mean")
                        scores_g = {}
                        best_v, best_w = None, 1e9
                        for v in grid:
                            feed_fn = (lambda _ci, lv=v: e2c.tail4_feeds(lv, enabled=True, lookahead_a=6)) if kind == "tail4" \
                                else (lambda _ci, tv=v: e2c.temperature_feeds(tv, enabled=True, lookahead_a=6))
                            d_rows = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]),
                                                  norm_q=8, norm_a=6, extra_feed_fn=feed_fn)
                                      for it in calib_dev]
                            w = float(ec.oasr_wer(dev_refs, [r["hypothesis"] for r in d_rows])["pooled_wer_percent"])
                            scores_g[str(v)] = round(w, 4)
                            if w < best_w:
                                best_w, best_v = w, v
                        calib_logs[f"exp2c_{kind}"] = {"calib_dev_oasr": scores_g, "selected": best_v}
                        print(f"[stage3] Exp2C {kind} calib_dev={scores_g} -> {best_v}", flush=True)
                        best_feed = (lambda _ci, lv=best_v: e2c.tail4_feeds(lv, enabled=True, lookahead_a=6)) if kind == "tail4" \
                            else (lambda _ci, tv=best_v: e2c.temperature_feeds(tv, enabled=True, lookahead_a=6))
                        rows = [_run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]),
                                            norm_q=8, norm_a=6, extra_feed_fn=best_feed)
                                for it in dev_screen]
                        arms[nm] = _eval_arm(nm, dev_screen, rows, base_edits=base_edits, base_refs=base_refs,
                                             wn=wn, total_audio_s=total_audio_s,
                                             config_info={"Q": 8, "A": 6, "halo": "mean", "exp2c": kind,
                                                          "param": best_v, "tune_split": "calib_dev_10"})
                        print(f"[stage3] {nm:24s} OASR={arms[nm]['accuracy']['wer_percent']:.4f}% "
                              f"({arms[nm]['accuracy']['edits']}/640) RTF={arms[nm]['compute']['compute_rtf']:.4f}", flush=True)
                    finally:
                        del tdt_dec, sess
                        gc.collect()

    # Holm correction across all Stage-3 arms
    holm = _holm({nm: a["paired_vs_q8a6_base"]["bootstrap"]["p_two_sided_bootstrap"] for nm, a in arms.items()})
    for nm, adj in holm.items():
        arms[nm]["paired_vs_q8a6_base"]["bootstrap"]["p_holm_adjusted"] = adj

    out_doc = {
        "schema": "frost.stage3_tier_a_probes.v1",
        "parent_commit": _git_sha(),
        "dataset": {"name": "dev_screen", "clips": 30, "audio_s": round(total_audio_s, 3), "locked": False},
        "calibration_logs": calib_logs,
        "runtime": {
            "wall_s": round(time.perf_counter() - t0_all, 3),
            "peak_rss_mb": _peak_rss_mb(),
            "ort_version": ort_ver,
            "threads": 2,
            "session_guard": guard.stats(),
        },
        "arms": arms,
        "locked_eval_run": False,
    }
    out_path = Path(args.out_json).resolve()
    s3._write_json_atomic(out_path, s3.to_jsonable(out_doc))
    print(f"\n=== STAGE 3 SUMMARY ({out_path}) ===")
    for nm, rec in arms.items():
        acc = rec["accuracy"]
        pr = rec["paired_vs_q8a6_base"]
        print(f"  {nm:26s} | OASR={acc['wer_percent']:7.4f}% ({acc['edits']:2d}/640, d={pr['net_edits_delta']:+3d}) "
              f"| RTF={rec['compute']['compute_rtf']:.4f} | Z1={rec['safety']['collapse_rows']} "
              f"| p_holm={pr['bootstrap']['p_holm_adjusted']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
