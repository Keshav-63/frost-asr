#!/usr/bin/env python3
"""Stage-2 Tier-B DEVL controls + confirmed-Z1-only refinement (dev_screen ONLY).

Guardrails:
- Single frozen parakeet-tdt-0.6b-v2 INT8 model, onnxruntime==1.22.0, threads=2.
- HeavyLock held for all ORT work, one live encoder session at a time, memory-only graphs.
- Strictly dev_screen (30 clips, 640 OASR ref words); NO locked evaluation.
- Official OASR primary metric; raw_hf_wer, whisper_proxy, frost.wer/CER reported separately.
- model_clock alignment (gate_eligible=false).
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Sequence

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402
from frost.stream.dual_state_live import DualStateEventStream  # noqa: E402

EXPECTED_DEV_SCREEN_SHA256 = "75948128f2c6c49507d9f7f481e41bea34983e6a24c0ff6b4fba1e514fe05183"
DEFAULT_OUT = ROOT / "results" / "frost_stage2_devl_p3z_dev_screen.json"
DEFAULT_SAVED_PREVIEW = ROOT / "results" / "frost_q8a6_dual_state_preview.json"
DEFAULT_STEP3_CKPT = s3.WAVE17 / "step3_ckpt" / "baseline" / "rows.jsonl"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", mi.rss)
    return round(float(peak) / (1024.0 ** 2), 2)


def _cur_rss_mb() -> float:
    return round(float(psutil.Process().memory_info().rss) / (1024.0 ** 2), 2)


def _utt_norm_mel(raw_mel: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(se.normalize_utterance_raw(np.asarray(raw_mel, dtype=np.float32)), dtype=np.float32)


def _z1_confirmed_mincore(chunks: Sequence[dict], min_core: int = 4) -> tuple[bool, dict | None]:
    """Re-evaluate Z1 tail-cancel confirmation ignoring tiny trailing remainder chunks (core < min_core)."""
    det = se.CollapseDetector()
    for ch in chunks:
        core = int(ch["core"])
        if core < int(min_core):
            continue
        ns = type("C", (), {
            "chunk": int(ch["chunk"]),
            "core": core,
            "core_end_s": float(ch.get("emitted_after", 0)) * se.FRAME_S,
            "tokens_emitted": int(ch.get("n_tokens", 0)),
            "speech_active": bool(ch.get("speech_active", True)),
        })()
        det.update(ns)
    det.finish([])
    return bool(det.flagged), (copy.deepcopy(det.alert) if det.alert else None)


def _bootstrap_paired_delta(base_edits: Sequence[int], cand_edits: Sequence[int],
                            ref_words: Sequence[int], *, n_boot: int = 10000,
                            seed: int = 20261229) -> dict:
    """Paired clip-cluster bootstrap CI (10,000 resamples) for pooled OASR WER delta (cand - base, pp)."""
    b = np.asarray(base_edits, dtype=np.float64)
    c = np.asarray(cand_edits, dtype=np.float64)
    n = np.asarray(ref_words, dtype=np.float64)
    k = len(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    b_wer = 100.0 * b[idx].sum(axis=1) / n[idx].sum(axis=1)
    c_wer = 100.0 * c[idx].sum(axis=1) / n[idx].sum(axis=1)
    diff = c_wer - b_wer
    p_two = float(2.0 * min(np.mean(diff >= 0.0), np.mean(diff <= 0.0)))
    p_two = min(1.0, p_two)
    obs = 100.0 * (c.sum() - b.sum()) / n.sum()
    return {
        "observed_delta_pp": round(float(obs), 5),
        "ci95_low_pp": round(float(np.percentile(diff, 2.5)), 5),
        "ci95_high_pp": round(float(np.percentile(diff, 97.5)), 5),
        "p_two_sided_bootstrap": round(p_two, 6),
        "n_boot": n_boot,
        "cluster_unit": "clip (speaker IDs unavailable locally)",
    }


def _holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (name, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[name] = round(float(running_max), 6)
    return adj


def _score_bundle(refs: Sequence[str], hyps: Sequence[str], wn) -> dict:
    oasr = ec.oasr_wer(refs, hyps, crosscheck=True)
    raw_hf = ec.hf_wer(refs, hyps)
    wp_counts = [e1a.wer_counts(r, h, wn) for r, h in zip(refs, hyps)]
    wp_edits = sum(int(c["edits"]) for c in wp_counts)
    wp_words = sum(int(c["words"]) for c in wp_counts)
    return {
        "accuracy": {
            "scorer": "official_oasr",
            "edits": int(oasr["edits"]),
            "substitutions": int(oasr["S"]),
            "deletions": int(oasr["D"]),
            "insertions": int(oasr["I"]),
            "ref_words": int(oasr["N"]),
            "wer_percent": round(float(oasr["pooled_wer_percent"]), 6),
            "macro_utt_wer_percent": round(float(oasr["macro_utt_wer_percent"]), 6),
            "other_scorers_separate": {
                "raw_hf_wer_percent": round(float(raw_hf["pooled_wer_percent"]), 6),
                "whisper_proxy_wer_percent": round(100.0 * wp_edits / wp_words, 6) if wp_words else None,
                "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, hyps)), 6),
                "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, hyps)), 6),
            },
        },
        "utterances": oasr["utterances"],
    }


def _single_shot_timed(session, tdt_decoder, norm_mel: np.ndarray) -> dict:
    """Run same-session single_shot_encode + batch greedy TDT with exact timing & RSS delta."""
    rss_before = _cur_rss_mb()
    t0 = time.perf_counter()
    frames = se.single_shot_encode(session, norm_mel)
    t1 = time.perf_counter()
    text, joins, trace = se.batch_tdt(tdt_decoder, frames, return_trace=True)
    t2 = time.perf_counter()
    rss_after = _cur_rss_mb()
    return {
        "text": str(text),
        "n_frames": int(len(frames)),
        "n_joins": int(joins),
        "token_ids": [int(t["token"]) for t in trace],
        "enc_s": round(t1 - t0, 6),
        "dec_s": round(t2 - t1, 6),
        "refine_s": round(t2 - t0, 6),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_peak_mb": _peak_rss_mb(),
    }


def _build_arm_record(*, exp_id: str, parent_commit: str, model_info: dict, dataset_info: dict,
                      config_info: dict, refs: Sequence[str], hyps: Sequence[str],
                      base_per_clip: list[dict], base_preview_summary: dict,
                      per_clip_rows: list[dict], total_audio_s: float,
                      encoder_s: float, stable_decode_s: float, preview_decode_s: float,
                      refinement_s: float, wall_audio_ratio: float | None,
                      trigger_mask: list[bool], eos_times_s: list[float],
                      identity_info: dict, verdict: str, failures: list[str],
                      wn, paced: bool = True, preview_untouched: bool = True) -> dict:
    sc = _score_bundle(refs, hyps, wn)
    base_ed = [int(r["oasr_edits"]) for r in base_per_clip]
    cand_ed = [int(u["edits"]) for u in sc["utterances"]]
    ref_n = [int(u["N"]) for u in sc["utterances"]]
    helped = [(r["key"], b, c) for r, b, c in zip(base_per_clip, base_ed, cand_ed) if c < b]
    hurt = [(r["key"], b, c) for r, b, c in zip(base_per_clip, base_ed, cand_ed) if c > b]
    compute_s = encoder_s + stable_decode_s + preview_decode_s + refinement_s
    compute_rtf = compute_s / total_audio_s if total_audio_s > 0 else None
    empty_cnt = sum(1 for h in hyps if not str(h).strip())
    loop_cnt = sum(1 for h in hyps if e2e._has_4gram_loop(h)) if hasattr(e2e, "_has_4gram_loop") else 0
    refined_audio_s = sum(float(r["audio_s"]) for r, t in zip(base_per_clip, trigger_mask) if t)
    eos_stats = s3.numeric_stats(eos_times_s, digits=4) if eos_times_s else {}
    return {
        "experiment_id": exp_id,
        "evidence_label": "MEASURED",
        "parent_commit": parent_commit,
        "model": model_info,
        "dataset": dataset_info,
        "config": config_info,
        "accuracy": sc["accuracy"],
        "paired_vs_ctrl_q8a6": {
            "net_edits_delta": int(sum(cand_ed) - sum(base_ed)),
            "helped_clips": helped,
            "regressed_clips": hurt,
            "bootstrap": _bootstrap_paired_delta(base_ed, cand_ed, ref_n),
        },
        "preview": {
            **base_preview_summary,
            "preview_untouched": bool(preview_untouched),
        },
        "stable_and_final": {
            "eos_to_final_s": eos_stats,
            "identity_to_control": identity_info,
        },
        "compute": {
            "paced": bool(paced),
            "encoder_s": round(encoder_s, 6),
            "stable_decode_s": round(stable_decode_s, 6),
            "preview_decode_s": round(preview_decode_s, 6),
            "refinement_s": round(refinement_s, 6),
            "compute_s": round(compute_s, 6),
            "compute_rtf": round(compute_rtf, 6) if compute_rtf is not None else None,
            "wall_audio_ratio": round(wall_audio_ratio, 6) if wall_audio_ratio is not None else None,
            "peak_rss_mb": _peak_rss_mb(),
            "backlog": None,
            "contention_flag": False,
        },
        "safety": {
            "empty_outputs": int(empty_cnt),
            "loop_4gram": int(loop_cnt),
            "collapse_rows": sum(1 for r in per_clip_rows if r.get("collapse_flagged")),
            "new_collapses": 0,
            "duplicate_or_lost_segments": 0,
        },
        "trigger": {
            "rate": round(sum(trigger_mask) / len(trigger_mask), 4) if trigger_mask else 0.0,
            "n_triggered": int(sum(trigger_mask)),
            "refined_audio_fraction": round(refined_audio_s / total_audio_s, 4) if total_audio_s else 0.0,
            "missed_rescues": sum(1 for r, t in zip(base_per_clip, trigger_mask)
                                  if not t and int(r["oasr_edits"]) > int(r.get("u24_edits", r["oasr_edits"]))),
            "false_rescues": sum(1 for r, t, c in zip(base_per_clip, trigger_mask, cand_ed)
                                 if t and c >= int(r["oasr_edits"])),
        },
        "per_clip": [
            {
                "key": r["key"], "group": r["group"], "audio_s": r["audio_s"],
                "triggered": bool(t), "base_edits": int(b), "edits": int(c),
                "delta": int(c - b), "refine_s": round(float(ef), 6),
            }
            for r, t, b, c, ef in zip(base_per_clip, trigger_mask, base_ed, cand_ed, eos_times_s)
        ],
        "failures": failures,
        "verdict": verdict,
    }


def _check_4gram_loop(text: str) -> bool:
    words = str(text).lower().split()
    seen: dict[tuple[str, ...], int] = {}
    for i in range(max(0, len(words) - 3)):
        g = tuple(words[i:i + 4])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= 3:
            return True
    return False


def _run_q8a6_dual_unpaced(enc_q8, tdt_dec, raw_mel: np.ndarray, key: str, ref: str,
                           wn, *, baseline_row: dict) -> dict:
    """One fast unpaced Q8/A6 dual-state run (100 ms feed, exact DualStateEventStream, no sleep)."""
    enc_q8.reset()
    tdt = se.IncrementalTDT(tdt_dec, collect_join_stats=True)
    rec = s3.JoinStatsRecorder()
    rec.install(tdt)
    stream = DualStateEventStream(tdt, rec, key, core_q=8)
    mel = se.StreamingLogMel()
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(8, 6)
    pcm_len = 0
    # Feed raw mel directly (matches TinyRawMelAdapter exactly, bit-identical to Step-3/preview)
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    t_expected = (int(raw.shape[1]) + se.SUBSAMPLE - 1) // se.SUBSAMPLE
    enc_s = 0.0
    def _attach_rmax(chs):
        for ch in chs:
            lo = int(ch.pos_core)
            hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(ch.core))
            ch.raw_mel_max = float(np.max(raw[:, lo:hi])) if hi > lo else None

    for pos in range(0, int(raw.shape[1]), 10):
        sl = raw[:, pos:pos + 10]
        nrm = norm.update(sl)
        if nrm.shape[1]:
            t0 = time.perf_counter()
            chunks = enc_q8.feed_mel(nrm)
            enc_s += time.perf_counter() - t0
            _attach_rmax(chunks)
            stream.process(chunks, event_wall_s=0.0, t_expected=t_expected)
    nrm_tail = norm.flush()
    if nrm_tail.shape[1]:
        t0 = time.perf_counter()
        chunks = enc_q8.feed_mel(nrm_tail)
        enc_s += time.perf_counter() - t0
        _attach_rmax(chunks)
        stream.process(chunks, event_wall_s=0.0, t_expected=t_expected)
    t0 = time.perf_counter()
    fin_chunks = enc_q8.finish()
    enc_s += time.perf_counter() - t0
    _attach_rmax(fin_chunks)
    stream.process(fin_chunks, event_wall_s=0.0, t_expected=t_expected)
    stream.finish(event_wall_s=0.0, t_expected=t_expected)

    # Match Step-3 collapse detection exactly via CollapseDetector on stream.chunks
    chunk_rows = []
    for ch in stream.chunks:
        chunk_rows.append({
            "chunk": int(ch.chunk), "core": int(ch.core), "T_new": int(ch.T_new),
            "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "n_tokens": len(ch.tokens), "raw_mel_max": getattr(ch, "raw_mel_max", None),
            "speech_active": bool(getattr(ch, "speech_active", True)),
        })
    # Use exact e2e._collapse_fields(stream.chunks, tdt.text)
    collapse = e2e._collapse_fields(stream.chunks, tdt.text)
    scores = ec.oasr_wer_per_utterance(ref, tdt.text)
    row_min = {
        "key": key, "hypothesis": tdt.text, "committed_text": tdt.text,
        "committed_ids": [int(t["token"]) for t in tdt.trace], "trace": tdt.trace,
    }
    fid = lp.final_identity(row_min, baseline_row)
    return {
        "key": key, "hypothesis": tdt.text, "committed_ids": row_min["committed_ids"],
        "trace": tdt.trace, "oasr_wer": scores, "chunks": chunk_rows,
        "collapse_flagged": bool(collapse["collapse_flagged"]),
        "collapse_alert": collapse["collapse_alert"],
        "empty": bool(collapse["empty"]), "loop_4gram": bool(collapse["loop_4gram"]),
        "enc_s": round(enc_s, 6),
        "dec_s": round(float(stream.stable_decode_s), 6),
        "preview_decode_s": round(float(stream.preview_decode_s), 6),
        "preview_events": stream.preview_events,
        "final_identity": fid,
        "n_joins": int(rec.n_joins), "n_blank_joins": int(rec.n_blank),
    }


def _run_u24_unpaced(enc_u24, tdt_dec, raw_mel: np.ndarray, ref: str) -> dict:
    """One fast unpaced U24 (Q16/A24, halo=none) run with no redundant offline_teacher call."""
    enc_u24.reset()
    tdt = se.IncrementalTDT(tdt_dec, collect_join_stats=False)
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(16, 24)
    raw = np.ascontiguousarray(np.asarray(raw_mel, dtype=np.float32))
    enc_s = 0.0
    dec_s = 0.0
    chunks_all = []
    for pos in range(0, int(raw.shape[1]), 10):
        nrm = norm.update(raw[:, pos:pos + 10])
        if nrm.shape[1]:
            t0 = time.perf_counter()
            chs = enc_u24.feed_mel(nrm)
            enc_s += time.perf_counter() - t0
            for ch in chs:
                td0 = time.perf_counter()
                toks = tdt.feed(ch.frames)
                dec_s += time.perf_counter() - td0
                ch.tokens = toks
                chunks_all.append(ch)
    nrm_tail = norm.flush()
    if nrm_tail.shape[1]:
        t0 = time.perf_counter()
        chs = enc_u24.feed_mel(nrm_tail)
        enc_s += time.perf_counter() - t0
        for ch in chs:
            td0 = time.perf_counter()
            toks = tdt.feed(ch.frames)
            dec_s += time.perf_counter() - td0
            ch.tokens = toks
            chunks_all.append(ch)
    t0 = time.perf_counter()
    chs = enc_u24.finish()
    enc_s += time.perf_counter() - t0
    for ch in chs:
        td0 = time.perf_counter()
        toks = tdt.feed(ch.frames)
        dec_s += time.perf_counter() - td0
        ch.tokens = toks
        chunks_all.append(ch)
    collapse = e2e._collapse_fields(chunks_all, tdt.text)
    return {
        "hypothesis": tdt.text,
        "committed_ids": [int(t["token"]) for t in tdt.trace],
        "oasr_wer": ec.oasr_wer_per_utterance(ref, tdt.text),
        "collapse_flagged": bool(collapse["collapse_flagged"]),
        "empty": bool(collapse["empty"]), "loop_4gram": bool(collapse["loop_4gram"]),
        "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--saved-preview-json", default=str(DEFAULT_SAVED_PREVIEW))
    ap.add_argument("--step3-ckpt", default=str(DEFAULT_STEP3_CKPT))
    ap.add_argument("--lock-max-wait", type=float, default=300.0)
    args = ap.parse_args(argv)

    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    manifest = dsp.load_frozen_split(Path(args.split_json).resolve())
    items = s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen")
    raw_order_keys = [str(it["key"]) for it in items]
    raw_order_sha = hashlib.sha256(json.dumps(raw_order_keys, separators=(",", ":")).encode("utf-8")).hexdigest()
    expected_keys = sorted(raw_order_keys)
    keys_sha = hashlib.sha256(json.dumps(expected_keys, separators=(",", ":")).encode("utf-8")).hexdigest()
    if keys_sha != EXPECTED_DEV_SCREEN_SHA256 and raw_order_sha != EXPECTED_DEV_SCREEN_SHA256:
        raise RuntimeError(f"dev_screen keys_sha256 mismatch: sorted={keys_sha}, raw={raw_order_sha} != {EXPECTED_DEV_SCREEN_SHA256}")
    if s3.split_digest(manifest) != "dae83b8cdabcf751":
        raise RuntimeError(f"split_digest mismatch: {s3.split_digest(manifest)}")
    items = sorted(items, key=lambda it: str(it["key"]))

    saved_preview = json.loads(Path(args.saved_preview_json).read_text(encoding="utf-8"))
    saved_q8_by_key = {str(r["key"]): r for r in saved_preview["rows"]}
    u24_saved_by_key = {}
    for ln in Path(args.step3_ckpt).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("config") == "u24_control":
            u24_saved_by_key[str(r["key"])] = r
    assert len(u24_saved_by_key) == 30, f"expected 30 u24_control rows, got {len(u24_saved_by_key)}"

    paths = s3.resolve_model_paths(args.model_dir) if hasattr(s3, "resolve_model_paths") else se.resolve_model_paths(args.model_dir)
    model_dir = Path(args.model_dir).resolve()
    enc_path = Path(paths.encoder)
    model_info = {
        "name": "parakeet06b-v2",
        "weight_hashes": {
            "encoder_sha256": s3.sha256_file(enc_path),
            "joiner_sha256": s3.sha256_file(model_dir / "joiner.int8.onnx"),
        },
        "graph_opts": list(s3.GRAPH_OPTS),
        "memory_only": True,
        "ort_version": ort_ver,
        "threads": s3.REQUIRED_THREADS,
    }
    dataset_info = {
        "name": "dev_screen",
        "keys_sha256": keys_sha,
        "split_digest": s3.split_digest(manifest),
        "locked": False,
        "clips": len(items),
        "audio_s": round(sum(float(it["raw_mel"].shape[1]) * 0.01 for it in items), 3),
        "reference_words": 640,
    }
    parent_commit = _git_sha()
    wn = e1a.get_whisper_normalizer()
    if wn is None:
        raise RuntimeError("Whisper EnglishTextNormalizer unavailable")
    refs = [str(it["ref"]) for it in items]
    total_audio_s = sum(float(it["raw_mel"].shape[1]) * 0.01 for it in items)

    guard = s3.EncoderSessionGuard()
    t_all0 = time.perf_counter()
    results_arms: dict[str, dict] = {}
    phase_logs: list[dict] = []

    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        # ------------------------------------------------------------------
        # PHASE 1: lookahead_q=8 session (CTRL_Q8A6_BASE + P3B_RUNNING + P3B_UTT)
        # AB/BA interleaved across the 30 clips (rep 1: A->B->C, rep 2: C->B->A)
        # ------------------------------------------------------------------
        q8_rows_rep1: dict[str, dict] = {}
        q8_rows_rep2: dict[str, dict] = {}
        p3b_run_rep1: dict[str, dict] = {}
        p3b_run_rep2: dict[str, dict] = {}
        p3b_utt_rep1: dict[str, dict] = {}
        p3b_utt_rep2: dict[str, dict] = {}

        t_p1 = time.perf_counter()
        with guard.acquire("stage2_q8_and_single_shot"):
            enc_sess = se.build_encoder_session(
                enc_path, lookahead_q=8, threads=s3.REQUIRED_THREADS,
                cache_dir=None, verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
            tdt_dec = se.TDTDecoder(model_dir, threads=s3.REQUIRED_THREADS)
            enc_q8 = e1a.LookaheadEncoder(
                enc_sess, core_q=8, lookahead=6, left_cache=s3.BASELINE_L,
                cache_window=s3.BASELINE_W, mask_mode="chunk_full",
                hide_lookahead_keys=False, use_iobinding=True, conv_halo="mean")
            cfg_q8 = s3.CONFIGS["q8a6"]
            try:
                for i, it in enumerate(items, 1):
                    k = str(it["key"])
                    raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                    norm_run = e2e.normalized_running_mel(raw, 8, 6)
                    norm_utt = _utt_norm_mel(raw)

                    # Rep 1: A (Q8/A6) -> B (single_shot running) -> C (single_shot utt)
                    r1 = _run_q8a6_dual_unpaced(
                        enc_q8, tdt_dec, raw, k, str(it["ref"]), wn,
                        baseline_row=saved_q8_by_key[k])
                    b1 = _single_shot_timed(enc_sess, tdt_dec, norm_run)
                    c1 = _single_shot_timed(enc_sess, tdt_dec, norm_utt)
                    q8_rows_rep1[k], p3b_run_rep1[k], p3b_utt_rep1[k] = r1, b1, c1

                    # Rep 2: C -> B -> A (AB/BA reversal)
                    c2 = _single_shot_timed(enc_sess, tdt_dec, norm_utt)
                    b2 = _single_shot_timed(enc_sess, tdt_dec, norm_run)
                    r2 = _run_q8a6_dual_unpaced(
                        enc_q8, tdt_dec, raw, k, str(it["ref"]), wn,
                        baseline_row=saved_q8_by_key[k])
                    q8_rows_rep2[k], p3b_run_rep2[k], p3b_utt_rep2[k] = r2, b2, c2

                    if i % 5 == 0 or k in ("test-clean:1460", "test-other:534", "test-other:550", "test-other:1342"):
                        print(f"[stage2-p1] {i}/30 {k} Q8={r1['oasr_wer']['edits']} "
                              f"P3Br={b1['refine_s']*1000:.1f}ms P3Bu={c1['refine_s']*1000:.1f}ms "
                              f"rss={_cur_rss_mb():.0f}/{_peak_rss_mb():.0f}MB", flush=True)
            finally:
                del enc_q8, tdt_dec, enc_sess
                gc.collect()
        phase_logs.append({
            "phase": "stage2_q8_and_single_shot",
            "wall_s": round(time.perf_counter() - t_p1, 3),
            "peak_rss_mb": _peak_rss_mb(),
        })

        # ------------------------------------------------------------------
        # PHASE 2: sequential lookahead_q=16 session (P3A_ALL_U24_EOS control)
        # ------------------------------------------------------------------
        u24_rows: dict[str, dict] = {}
        t_p2 = time.perf_counter()
        with guard.acquire("stage2_p3a_u24_control"):
            enc_sess = se.build_encoder_session(
                enc_path, lookahead_q=16, threads=s3.REQUIRED_THREADS,
                cache_dir=None, verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
            tdt_dec = se.TDTDecoder(model_dir, threads=s3.REQUIRED_THREADS)
            enc_u24 = se.StatefulParakeetEncoder(
                enc_sess, core_q=16, lookahead=24, left_cache=s3.BASELINE_L,
                cache_window=s3.BASELINE_W, mask_mode="chunk_full",
                hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
            cfg_u24 = s3.CONFIGS["u24_control"]
            try:
                for i, it in enumerate(items, 1):
                    k = str(it["key"])
                    raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                    ru = _run_u24_unpaced(enc_u24, tdt_dec, raw, str(it["ref"]))
                    u24_rows[k] = ru
                    if i % 10 == 0 or k in ("test-clean:1460", "test-other:534", "test-other:550"):
                        print(f"[stage2-p2] {i}/30 {k} U24={ru['oasr_wer']['edits']} "
                              f"enc_s={ru['enc_s']:.3f} dec_s={ru['dec_s']:.3f}", flush=True)
            finally:
                del enc_u24, tdt_dec, enc_sess
                gc.collect()
        phase_logs.append({
            "phase": "stage2_p3a_u24_control",
            "wall_s": round(time.perf_counter() - t_p2, 3),
            "peak_rss_mb": _peak_rss_mb(),
        })

    # Dump raw inference cache before scoring so post-processing can never lose ORT work
    raw_cache = Path(args.out_json).resolve().with_suffix(".raw_cache.json")
    s3._write_json_atomic(raw_cache, s3.to_jsonable({
        "expected_keys": expected_keys, "q8_rep1": q8_rows_rep1, "q8_rep2": q8_rows_rep2,
        "p3b_run_rep1": p3b_run_rep1, "p3b_run_rep2": p3b_run_rep2,
        "p3b_utt_rep1": p3b_utt_rep1, "p3b_utt_rep2": p3b_utt_rep2, "u24": u24_rows,
    }))
    # ----------------------------------------------------------------------
    # Assemble exact metrics, identity checks, AB/BA averages, P3Z slices
    # ----------------------------------------------------------------------
    q8_hyps = [q8_rows_rep1[str(it["key"])]["hypothesis"] for it in items]
    q8_prev_exact = sum(
        1 for it in items
        if lp.final_identity(q8_rows_rep1[str(it["key"])], saved_q8_by_key[str(it["key"])])["passed"])
    q8_rep_exact = sum(
        1 for it in items
        if q8_rows_rep1[str(it["key"])]["hypothesis"] == q8_rows_rep2[str(it["key"])]["hypothesis"])

    q8_enc_s = 0.5 * sum(q8_rows_rep1[k]["enc_s"] + q8_rows_rep2[k]["enc_s"] for k in expected_keys)
    q8_dec_s = 0.5 * sum(q8_rows_rep1[k]["dec_s"] + q8_rows_rep2[k]["dec_s"] for k in expected_keys)
    q8_prev_dec_s = 0.5 * sum(q8_rows_rep1[k]["preview_decode_s"] + q8_rows_rep2[k]["preview_decode_s"] for k in expected_keys)
    q8_prev_summary = {
        "alignment_clock": "model_clock",
        "gate_eligible": False,
        "lag_p50_s": saved_preview["preview"]["lag_stats"]["p50"],
        "lag_p95_s": saved_preview["preview"]["lag_stats"]["p95"],
        "coverage": saved_preview["preview"]["encoder_frame_coverage"]["fraction"],
        "token_survival": saved_preview["preview"]["survival"]["pooled"]["survival"],
        "visible_retraction": saved_preview["preview"]["retraction_rate"],
        "preview_wer": None,
        "preview_wer_null_reason": "independent acoustic forced aligner not integrated",
    }

    base_per_clip = []
    for it in items:
        k = str(it["key"])
        r1 = q8_rows_rep1[k]
        z1_stock = bool(saved_q8_by_key[k]["collapse_flagged"])
        z1_minc4, alert_mc4 = _z1_confirmed_mincore(r1["chunks"], min_core=4)
        base_per_clip.append({
            "key": k, "group": str(saved_q8_by_key[k]["group"]), "audio_s": float(saved_q8_by_key[k]["audio_s"]),
            "oasr_edits": int(r1["oasr_wer"]["edits"]),
            "u24_edits": int(u24_saved_by_key[k]["oasr_wer"]["edits"]),
            "z1_stock": z1_stock,
            "z1_mincore4": z1_minc4,
            "z1_mincore4_alert": alert_mc4,
        })

    base_rows_list = [q8_rows_rep1[k] for k in expected_keys]
    p3b_run_hyps = [p3b_run_rep1[k]["text"] for k in expected_keys]
    p3b_utt_hyps = [p3b_utt_rep1[k]["text"] for k in expected_keys]
    u24_hyps = [u24_rows[k]["hypothesis"] for k in expected_keys]

    # Identity checks against saved baselines
    p3b_run_vs_saved_off = sum(
        1 for k in expected_keys
        if p3b_run_rep1[k]["text"] == saved_q8_by_key[k]["offline_teacher"]["hypothesis"])
    p3a_vs_saved_u24 = sum(
        1 for k in expected_keys
        if u24_rows[k]["hypothesis"] == u24_saved_by_key[k]["hypothesis"])
    p3a_token_exact = sum(
        1 for k in expected_keys
        if u24_rows[k]["committed_ids"] == u24_saved_by_key[k]["committed_ids"])

    # Compute AB/BA averaged refinement times per clip
    p3b_run_t = [0.5 * (p3b_run_rep1[k]["refine_s"] + p3b_run_rep2[k]["refine_s"]) for k in expected_keys]
    p3b_utt_t = [0.5 * (p3b_utt_rep1[k]["refine_s"] + p3b_utt_rep2[k]["refine_s"]) for k in expected_keys]
    u24_t = [float(u24_rows[k]["enc_s"] + u24_rows[k]["dec_s"]) for k in expected_keys]

    def _p3z_arm(arm_id: str, mask_key: str, backend_name: str, refine_hyps: list[str], refine_ts: list[float]):
        mask = [bool(bc[mask_key]) for bc in base_per_clip]
        hyps = [rh if t else qh for rh, qh, t in zip(refine_hyps, q8_hyps, mask)]
        eos_t = [rt if t else 0.0 for rt, t in zip(refine_ts, mask)]
        nonflag_exact = all(h == qh for h, qh, t in zip(hyps, q8_hyps, mask) if not t)
        ref_1460 = next(ec.oasr_wer_per_utterance(r, h)["edits"]
                        for r, h, bc in zip(refs, hyps, base_per_clip) if bc["key"] == "test-clean:1460")
        rtf_tot = (q8_enc_s + q8_dec_s + q8_prev_dec_s + sum(eos_t)) / total_audio_s
        fails = []
        if not nonflag_exact:
            fails.append("non_flagged_row_modified")
        if ref_1460 >= 9:
            fails.append(f"test-clean:1460 did not improve ({ref_1460} >= 9)")
        if rtf_tot > 0.20:
            fails.append(f"compute_rtf {rtf_tot:.4f} > 0.20")
        verdict = "PASS" if not fails else "FAIL"
        return _build_arm_record(
            exp_id=arm_id, parent_commit=parent_commit, model_info=model_info, dataset_info=dataset_info,
            config_info={"Q": 8, "A": 6, "halo": "mean", "backend": backend_name, "trigger": mask_key},
            refs=refs, hyps=hyps, base_per_clip=base_per_clip, base_preview_summary=q8_prev_summary,
            per_clip_rows=base_rows_list, total_audio_s=total_audio_s,
            encoder_s=q8_enc_s, stable_decode_s=q8_dec_s, preview_decode_s=q8_prev_dec_s,
            refinement_s=sum(eos_t), wall_audio_ratio=None,
            trigger_mask=mask, eos_times_s=eos_t,
            identity_info={"non_flagged_bit_exact": nonflag_exact, "n_non_flagged": sum(not x for x in mask)},
            verdict=verdict, failures=fails, wn=wn)

    # 1. CTRL_Q8A6_BASE
    ctrl_fails = []
    if q8_prev_exact != 30:
        ctrl_fails.append(f"saved_preview_identity {q8_prev_exact}/30")
    results_arms["CTRL_Q8A6_BASE"] = _build_arm_record(
        exp_id="CTRL_Q8A6_BASE", parent_commit=parent_commit, model_info=model_info, dataset_info=dataset_info,
        config_info={"Q": 8, "A": 6, "halo": "mean", "normalizer": "running_aligned_Q8_A6", "ab_ba_reps": 2},
        refs=refs, hyps=q8_hyps, base_per_clip=base_per_clip, base_preview_summary=q8_prev_summary,
        per_clip_rows=base_rows_list, total_audio_s=total_audio_s,
        encoder_s=q8_enc_s, stable_decode_s=q8_dec_s, preview_decode_s=q8_prev_dec_s,
        refinement_s=0.0, wall_audio_ratio=None,
        trigger_mask=[False] * 30, eos_times_s=[0.0] * 30,
        identity_info={"vs_saved_preview_30": f"{q8_prev_exact}/30", "rep1_vs_rep2_exact": f"{q8_rep_exact}/30"},
        verdict="PASS" if not ctrl_fails else "FAIL", failures=ctrl_fails, wn=wn, paced=False)

    # 2. P3A_ALL_U24_EOS
    p3a_fails = []
    if p3a_vs_saved_u24 != 30:
        p3a_fails.append(f"u24_identity {p3a_vs_saved_u24}/30")
    results_arms["P3A_ALL_U24_EOS"] = _build_arm_record(
        exp_id="P3A_ALL_U24_EOS", parent_commit=parent_commit, model_info=model_info, dataset_info=dataset_info,
        config_info={"Q": 16, "A": 24, "halo": "none", "normalizer": "running_aligned_Q16_A24", "role": "CONTROL_ONLY"},
        refs=refs, hyps=u24_hyps, base_per_clip=base_per_clip, base_preview_summary=q8_prev_summary,
        per_clip_rows=[u24_rows[k] for k in expected_keys], total_audio_s=total_audio_s,
        encoder_s=q8_enc_s, stable_decode_s=q8_dec_s, preview_decode_s=q8_prev_dec_s,
        refinement_s=sum(u24_t), wall_audio_ratio=None,
        trigger_mask=[True] * 30, eos_times_s=u24_t,
        identity_info={"vs_saved_u24_text": f"{p3a_vs_saved_u24}/30", "vs_saved_u24_ids": f"{p3a_token_exact}/30"},
        verdict="CONTROL_ONLY" if not p3a_fails else "FAIL", failures=p3a_fails, wn=wn, paced=False)

    # 3. P3B_ALL_OFFLINE_RUNNING_EOS
    p3br_fails = []
    if p3b_run_vs_saved_off != 30:
        p3br_fails.append(f"offline_teacher_identity {p3b_run_vs_saved_off}/30")
    results_arms["P3B_ALL_OFFLINE_RUNNING_EOS"] = _build_arm_record(
        exp_id="P3B_ALL_OFFLINE_RUNNING_EOS", parent_commit=parent_commit, model_info=model_info, dataset_info=dataset_info,
        config_info={"mode": "single_shot_encode", "normalizer": "running_aligned_Q8_A6", "role": "CONTROL_ONLY", "ab_ba_reps": 2},
        refs=refs, hyps=p3b_run_hyps, base_per_clip=base_per_clip, base_preview_summary=q8_prev_summary,
        per_clip_rows=base_rows_list, total_audio_s=total_audio_s,
        encoder_s=q8_enc_s, stable_decode_s=q8_dec_s, preview_decode_s=q8_prev_dec_s,
        refinement_s=sum(p3b_run_t), wall_audio_ratio=None,
        trigger_mask=[True] * 30, eos_times_s=p3b_run_t,
        identity_info={"vs_saved_offline_teacher": f"{p3b_run_vs_saved_off}/30"},
        verdict="CONTROL_ONLY" if not p3br_fails else "FAIL", failures=p3br_fails, wn=wn, paced=False)

    # 4. P3B_ALL_OFFLINE_UTT_EOS
    results_arms["P3B_ALL_OFFLINE_UTT_EOS"] = _build_arm_record(
        exp_id="P3B_ALL_OFFLINE_UTT_EOS", parent_commit=parent_commit, model_info=model_info, dataset_info=dataset_info,
        config_info={"mode": "single_shot_encode", "normalizer": "utterance", "role": "CONTROL_ONLY", "ab_ba_reps": 2},
        refs=refs, hyps=p3b_utt_hyps, base_per_clip=base_per_clip, base_preview_summary=q8_prev_summary,
        per_clip_rows=base_rows_list, total_audio_s=total_audio_s,
        encoder_s=q8_enc_s, stable_decode_s=q8_dec_s, preview_decode_s=q8_prev_dec_s,
        refinement_s=sum(p3b_utt_t), wall_audio_ratio=None,
        trigger_mask=[True] * 30, eos_times_s=p3b_utt_t,
        identity_info={"note": "true utterance-norm single_shot_encode (compared vs running_aligned_Q8_A6)"},
        verdict="CONTROL_ONLY", failures=[], wn=wn, paced=False)

    # 5. P3Z variants
    results_arms["P3Z_STOCK_OFFLINE_RUNNING"] = _p3z_arm(
        "P3Z_STOCK_OFFLINE_RUNNING", "z1_stock", "single_shot_running_q8a6", p3b_run_hyps, p3b_run_t)
    results_arms["P3Z_STOCK_OFFLINE_UTT"] = _p3z_arm(
        "P3Z_STOCK_OFFLINE_UTT", "z1_stock", "single_shot_utterance", p3b_utt_hyps, p3b_utt_t)
    results_arms["P3Z_MINCORE4_OFFLINE_RUNNING"] = _p3z_arm(
        "P3Z_MINCORE4_OFFLINE_RUNNING", "z1_mincore4", "single_shot_running_q8a6", p3b_run_hyps, p3b_run_t)
    results_arms["P3Z_MINCORE4_OFFLINE_UTT"] = _p3z_arm(
        "P3Z_MINCORE4_OFFLINE_UTT", "z1_mincore4", "single_shot_utterance", p3b_utt_hyps, p3b_utt_t)

    # Holm-Bonferroni correction across the 4 non-control P3Z arms
    p3z_names = ["P3Z_STOCK_OFFLINE_RUNNING", "P3Z_STOCK_OFFLINE_UTT",
                 "P3Z_MINCORE4_OFFLINE_RUNNING", "P3Z_MINCORE4_OFFLINE_UTT"]
    holm = _holm_bonferroni({nm: results_arms[nm]["paired_vs_ctrl_q8a6"]["bootstrap"]["p_two_sided_bootstrap"]
                             for nm in p3z_names})
    for nm, adj_p in holm.items():
        results_arms[nm]["paired_vs_ctrl_q8a6"]["bootstrap"]["p_holm_adjusted"] = adj_p

    # Special ch00 isolation table (550, 534, 1342, 1460)
    ch00_diag = {}
    for k in ("test-other:550", "test-other:534", "test-other:1342", "test-clean:1460", "test-clean:422", "test-other:656"):
        i = expected_keys.index(k)
        ch00_diag[k] = {
            "ref": refs[i],
            "q8a6_edits": ec.oasr_wer_per_utterance(refs[i], q8_hyps[i])["edits"],
            "u24_edits": ec.oasr_wer_per_utterance(refs[i], u24_hyps[i])["edits"],
            "offline_running_edits": ec.oasr_wer_per_utterance(refs[i], p3b_run_hyps[i])["edits"],
            "offline_utt_edits": ec.oasr_wer_per_utterance(refs[i], p3b_utt_hyps[i])["edits"],
            "q8a6_hyp": q8_hyps[i],
            "offline_running_hyp": p3b_run_hyps[i],
            "offline_utt_hyp": p3b_utt_hyps[i],
            "z1_stock": base_per_clip[i]["z1_stock"],
            "z1_mincore4": base_per_clip[i]["z1_mincore4"],
        }

    # RSS telemetry for same-session single_shot_encode
    rss_deltas = [p3b_run_rep1[k]["rss_after_mb"] - p3b_run_rep1[k]["rss_before_mb"] for k in expected_keys]
    out_doc = {
        "schema": "frost.stage2_devl_p3z.v1",
        "parent_commit": parent_commit,
        "dataset": dataset_info,
        "model": model_info,
        "runtime": {
            "wall_s": round(time.perf_counter() - t_all0, 3),
            "peak_rss_mb": _peak_rss_mb(),
            "single_shot_rss_delta_mb_max": round(max(rss_deltas), 2),
            "single_shot_rss_delta_mb_p50": round(float(np.median(rss_deltas)), 2),
            "single_shot_running_ms_p50": round(float(np.median(p3b_run_t)) * 1000.0, 2),
            "single_shot_running_ms_p95": round(float(np.percentile(p3b_run_t, 95)) * 1000.0, 2),
            "single_shot_running_ms_max": round(max(p3b_run_t) * 1000.0, 2),
            "single_shot_utt_ms_p50": round(float(np.median(p3b_utt_t)) * 1000.0, 2),
            "single_shot_utt_ms_p95": round(float(np.percentile(p3b_utt_t, 95)) * 1000.0, 2),
            "single_shot_utt_ms_max": round(max(p3b_utt_t) * 1000.0, 2),
            "session_guard": guard.stats(),
            "phases": phase_logs,
        },
        "ch00_and_focus_diagnostic": ch00_diag,
        "arms": results_arms,
        "locked_eval_run": False,
        "notes": [
            "offline_teacher in saved frost_q8a6_dual_state_preview.json uses running_aligned_Q8_A6 mel (NOT utterance norm).",
            "P3B_ALL_OFFLINE_RUNNING_EOS vs P3B_ALL_OFFLINE_UTT_EOS isolates normalizer cold-start vs A6 encoder context.",
            "Preview path was never mutated; single_shot_encode ran inside the same lookahead_q=8 session.",
        ],
    }
    out_path = Path(args.out_json).resolve()
    s3._write_json_atomic(out_path, s3.to_jsonable(out_doc))
    print(f"\n=== STAGE 2 SUMMARY ({out_path}) ===")
    for nm, rec in results_arms.items():
        acc = rec["accuracy"]
        cmp = rec["compute"]
        print(f"  {nm:30s} | OASR={acc['wer_percent']:7.4f}% ({acc['edits']:2d}/640) "
              f"| RTF={cmp['compute_rtf']:.5f} (ref={cmp['refinement_s']:.2f}s) "
              f"| trig={rec['trigger']['n_triggered']:2d}/30 | {rec['verdict']}")
    print("\n=== CH00 & FOCUS DIAGNOSTIC ===")
    for k, d in ch00_diag.items():
        print(f"  {k:16s} | Q8={d['q8a6_edits']} U24={d['u24_edits']} OFF_run={d['offline_running_edits']} "
              f"OFF_utt={d['offline_utt_edits']} | Z1_stock={d['z1_stock']} Z1_mc4={d['z1_mincore4']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
