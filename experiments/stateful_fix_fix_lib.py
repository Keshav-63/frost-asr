"""Temp library for stateful_fix: KV-sliced / tail-pad streaming runner (same graph, no repo edits),
whole-single-shot frame dump, and data helpers. Reuses stateful_validate/sv_lib.py (verified harness,
lock helpers, data loaders, CFG)."""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SV = Path(__file__).resolve().parent
VALID = SV.parent / "stateful_validate"
if str(VALID) not in sys.path:
    sys.path.insert(0, str(VALID))
import sv_lib as sv  # noqa: E402

cl = sv.cl
CFG = sv.CFG
log = sv.log


def set_log(name):
    # sv_lib.set_log writes under stateful_validate; redirect to stateful_fix for these scripts
    sv._LOG_PATH = SV / name
    sv._LOG_PATH.write_text("", encoding="utf-8")


def run_stream(streamer, mel_norm, Q=16, L=32, mask_mode="chunk_full", lookahead=24,
               hide_lookahead_keys=False, collect_frames=False, cache_window=None,
               tail_pad_zeros=False, decode=True):
    """Streaming lookahead runner (copy of combined_lib.CombinedStreamer.run_lookahead) with two
    optional runner-side variants, defaulting to the original behavior:

    cache_window: int or None. If set (and L >= 0), only the last `cache_window` KV frames are kept
        in past_key/value and passed to the graph; the graph's `cache_len` input is set to the kept
        past length (past_len) and attn_mask is rebuilt for T_total = past_len + E. With
        cache_window = L (chunk_full mask) the attended key set and all relative query-key distances
        are identical to the full-cache run; older masked keys are dropped (bounded attention cost).
    tail_pad_zeros: if True, the last chunk's mel window is right-padded with zero feature frames up
        to a full 8*(Q+lookahead) window so E = Q+lookahead (instead of E = remaining frames), and
        only the core outputs are kept. Default False = combined_lib behavior (no padding).
    """
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    assert mel.ndim == 2 and mel.shape[0] == 128, mel.shape
    T_mel = int(mel.shape[1])
    T_expected = (T_mel + 7) // 8
    if cache_window is not None and L is not None and L >= 0:
        W = max(int(cache_window), int(L))
    else:
        W = int(cache_window) if (cache_window is not None and (L is None or L < 0)) else None
    conv_state = {f"conv_state_{k}": np.zeros((1, 1024, 4), dtype=np.float32) for k in range(cl.NL)}
    past = {}
    for k in range(cl.NL):
        past[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        past[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    cache_len = 0      # absolute core frames emitted (mel scheduling)
    past_len = 0       # KV frames actually passed as past (== min(cache_len, W) when slicing)
    dec = cl.IncrementalTDT(streamer.tdt) if decode else None
    frames = []
    rows = []
    while cache_len < T_expected:
        pos_core = 8 * cache_len
        if cache_len == 0:
            start = 0
            sub_start = 0
        else:
            start = pos_core - 8
            sub_start = 1
        target_end = min(T_mel, pos_core + 8 * (Q + lookahead))
        window = mel[:, start:target_end]
        if tail_pad_zeros and target_end < pos_core + 8 * (Q + lookahead):
            need = pos_core + 8 * (Q + lookahead) - start
            pad = need - window.shape[1]
            if pad > 0:
                window = np.concatenate([window, np.zeros((128, pad), dtype=np.float32)], axis=1)
        n_new = int(min(target_end, T_mel) - max(pos_core, start) if False else (window.shape[1] - (0 if sub_start == 0 else 8)))
        if tail_pad_zeros and target_end < pos_core + 8 * (Q + lookahead):
            n_new = int(target_end - pos_core)  # real new mel frames of this chunk
        E = int(math.ceil(window.shape[1] / 8.0)) - sub_start
        core = min(Q, E, T_expected - cache_len)
        T_total = past_len + E
        mask = cl.make_mask(E, past_len, L, mask_mode)
        if hide_lookahead_keys and E > core:
            mask = mask.copy()
            mask[:, :, :, past_len + core:] = True
        feeds = {
            "audio_signal": np.ascontiguousarray(window[None].astype(np.float32)),
            "length": np.array([window.shape[1]], dtype=np.int64),
            "sub_start": np.array([sub_start], dtype=np.int64),
            "attn_mask": mask,
            "cache_len": np.array(past_len, dtype=np.int64),
        }
        feeds.update(conv_state)
        feeds.update(past)
        t0 = time.perf_counter()
        outs = streamer.sess.run(None, feeds)
        dt = time.perf_counter() - t0
        d = dict(zip(streamer.out_names, outs))
        out = d["outputs"]
        assert out.shape == (1, 1024, E), (out.shape, E)
        chunk_frames = np.ascontiguousarray(out[0, :, :core].T)  # [core,1024]
        t1 = time.perf_counter()
        emitted = dec.feed(chunk_frames) if decode else []
        ddt = time.perf_counter() - t1
        if collect_frames:
            frames.append(chunk_frames.copy())
        rows.append({
            "chunk": len(rows), "mel_pos": pos_core, "mel_new": n_new, "mel_window": int(window.shape[1]),
            "sub_start": sub_start, "T_new": E, "core": core, "cache_len_before": past_len,
            "cache_len_abs": cache_len, "T_total": T_total, "masked_frac": float(mask.mean()),
            "enc_s": dt, "dec_s": ddt, "tokens_emitted": len(emitted),
        })
        keep = past_len + core
        if W is not None and keep > W:
            keep = W
        lo = past_len + core - keep
        hi = past_len + core
        for k in range(cl.NL):
            csn = d[f"conv_state_next_{k}"]
            if csn.shape == (1, 1024, 4):
                conv_state[f"conv_state_{k}"] = csn
            pk = d[f"present_key_{k}"]
            pv = d[f"present_value_{k}"]
            assert pk.shape[:3] == (1, 8, 128) and pv.shape[:2] == (1, 8), (pk.shape, pv.shape)
            past[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, lo:hi])
            past[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, lo:hi, :])
        past_len = keep
        cache_len += core
        del feeds, outs, d
    assert cache_len == T_expected, (cache_len, T_expected)
    res = {
        "frames": cache_len, "n_chunks": len(rows), "rows": rows,
        "enc_s": float(sum(r["enc_s"] for r in rows)),
        "dec_s": float(sum(r["dec_s"] for r in rows)),
        "past_len_end": past_len, "W": W,
    }
    if decode:
        res["text"] = dec.text
        res["raw"] = dec.raw
        res["n_tokens"] = len(dec.trace)
        res["n_joins"] = dec.joins
        res["trace"] = dec.trace
        res["chunk_tokens"] = [r["tokens_emitted"] for r in rows]
    if collect_frames:
        res["enc_frames"] = np.concatenate(frames, axis=0) if frames else np.zeros((0, 1024), np.float32)
    return res


def whole_frames(streamer, tdt, mel_norm):
    """One-shot full-utterance encode on the combined graph (cache_len=0, sub_start=0, all-False
    mask) = original single-shot encoder; returns frames [T,1024] and batch greedy TDT text."""
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    T_mel = int(mel.shape[1])
    T_expected = (T_mel + 7) // 8
    feeds = {
        "audio_signal": mel[None].astype(np.float32),
        "length": np.array([T_mel], dtype=np.int64),
        "sub_start": np.array([0], dtype=np.int64),
        "attn_mask": np.zeros((1, 1, T_expected, T_expected), dtype=bool),
        "cache_len": np.array(0, dtype=np.int64),
    }
    for k in range(cl.NL):
        feeds[f"conv_state_{k}"] = np.zeros((1, 1024, 4), dtype=np.float32)
        feeds[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        feeds[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    t0 = time.perf_counter()
    outs = streamer.sess.run(None, feeds)
    dt = time.perf_counter() - t0
    d = dict(zip(streamer.out_names, outs))
    out = d["outputs"]
    assert out.shape == (1, 1024, T_expected), (out.shape, T_expected)
    frames = np.ascontiguousarray(out[0].T)
    t1 = time.perf_counter()
    text, joins = cl.batch_tdt(tdt, frames)
    ddt = time.perf_counter() - t1
    return {"frames": frames, "text": text, "enc_s": float(dt), "dec_s": float(ddt), "n_joins": int(joins),
            "T": T_expected}


def frame_divergence(stream_frames, whole_frames):
    """Per-frame cosine, rel_l2, max_abs between streamed and whole single-shot encoder frames."""
    a = np.asarray(stream_frames, dtype=np.float64)
    b = np.asarray(whole_frames, dtype=np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    dot = (a * b).sum(axis=1)
    cos = dot / np.maximum(na * nb, 1e-12)
    diff = a - b
    rel = np.linalg.norm(diff, axis=1) / np.maximum(nb, 1e-12)
    maxabs = np.abs(diff).max(axis=1)
    return {"cos": cos, "rel_l2": rel, "max_abs": maxabs, "norm_stream": na, "norm_whole": nb}


def load_clean_rows(indices):
    rows = sv._parquet_rows("test.clean.parquet", set(indices), with_audio=True)
    items = []
    for gi in sorted(rows):
        x = rows[gi]["audio"]
        raw = sv.raw_logmel(x)
        items.append({"set": "test-clean", "idx": gi, "ref": rows[gi]["text"], "raw": raw,
                      "mel": sv.norm_pop(raw), "dur_s": len(x) / 16000.0})
    return items


def evaluate_items_fixed(streamer, tdt, items, cfg, label, heartbeat_cb=None, runner_kwargs=None,
                         progress_every=10):
    """Evaluate items (with precomputed normalized 'mel') using run_stream with runner_kwargs
    (e.g. cache_window=32, tail_pad_zeros=False). WER/CER + timings, compact per-utt records."""
    runner_kwargs = runner_kwargs or {}
    per_set = {}
    all_chunk_s = []
    set_names = []
    for it in items:
        if it["set"] not in set_names:
            set_names.append(it["set"])
    for sname in set_names:
        rows = [it for it in items if it["set"] == sname]
        utts = []
        for i, r in enumerate(rows):
            if heartbeat_cb:
                heartbeat_cb()
            t0 = time.perf_counter()
            res = run_stream(streamer, r["mel"], Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"],
                             lookahead=cfg["lookahead"], hide_lookahead_keys=cfg["hide"], decode=True, **runner_kwargs)
            wall = time.perf_counter() - t0
            chunk_s = [x["enc_s"] for x in res["rows"]]
            all_chunk_s.extend(chunk_s)
            utts.append({
                "set": sname, "idx": r["idx"], "dur_s": round(r["dur_s"], 4), "T_mel": int(r["mel"].shape[1]),
                "frames": int(res["frames"]), "n_chunks": int(res["n_chunks"]),
                "enc_s": round(res["enc_s"], 5), "dec_s": round(res["dec_s"], 5), "wall_s": round(wall, 5),
                "n_tokens": int(res["n_tokens"]), "n_joins": int(res["n_joins"]),
                "chunk_s": [round(x, 5) for x in chunk_s],
                "chunk_T_new": [int(x["T_new"]) for x in res["rows"]],
                "chunk_T_total": [int(x["T_total"]) for x in res["rows"]],
                "chunk_tokens": res.get("chunk_tokens"),
                "ref": r["ref"], "hyp": res["text"],
            })
            if (i + 1) % progress_every == 0 or i == 0:
                log(f"  {label} {sname} {i+1}/{len(rows)} idx={r['idx']} enc_s={res['enc_s']:.3f} chunks={res['n_chunks']} tokens={res['n_tokens']}")
        refs = [u["ref"] for u in utts]
        hyps = [u["hyp"] for u in utts]
        audio_s = sum(u["dur_s"] for u in utts)
        enc_s = sum(u["enc_s"] for u in utts)
        dec_s = sum(u["dec_s"] for u in utts)
        wall_s = sum(u["wall_s"] for u in utts)
        cs = np.array([x for u in utts for x in u["chunk_s"]], dtype=np.float64)
        summary = {
            "n": len(utts), "wer": round(sv.corpus_wer(refs, hyps), 4), "cer": round(sv.corpus_cer(refs, hyps), 4),
            "audio_s": round(audio_s, 2), "enc_s": round(enc_s, 2), "dec_s": round(dec_s, 2),
            "wall_s": round(wall_s, 2),
            "enc_rtf": round(enc_s / audio_s, 4), "end2end_rtf": round((enc_s + dec_s) / audio_s, 4),
            "total_wall_rtf": round(wall_s / audio_s, 4),
            "frames": int(sum(u["frames"] for u in utts)), "n_chunks": int(sum(u["n_chunks"] for u in utts)),
            "chunk_s_mean_ms": round(float(cs.mean() * 1000), 1),
            "chunk_s_p50_ms": round(float(np.median(cs) * 1000), 1),
            "chunk_s_p95_ms": round(float(np.percentile(cs, 95) * 1000), 1),
            "chunk_s_max_ms": round(float(cs.max() * 1000), 1),
            "n_tokens": int(sum(u["n_tokens"] for u in utts)),
            "n_joins": int(sum(u["n_joins"] for u in utts)),
        }
        per_set[sname] = {"summary": summary, "utts": utts}
        log(f"  >>> {label} {sname}: n={summary['n']} WER {summary['wer']:.4f} CER {summary['cer']:.4f} "
            f"enc_rtf {summary['enc_rtf']:.4f} e2e_rtf {summary['end2end_rtf']:.4f} "
            f"chunk ms mean/p50/p95/max {summary['chunk_s_mean_ms']}/{summary['chunk_s_p50_ms']}/"
            f"{summary['chunk_s_p95_ms']}/{summary['chunk_s_max_ms']} chunks={summary['n_chunks']}")
    cs_all = np.array(all_chunk_s, dtype=np.float64)
    return {"label": label, "config": cfg, "runner_kwargs": {k: v for k, v in runner_kwargs.items()},
            "sets": per_set,
            "overall_chunk_s": {"mean_ms": round(float(cs_all.mean() * 1000), 1),
                                "p50_ms": round(float(np.median(cs_all) * 1000), 1),
                                "p95_ms": round(float(np.percentile(cs_all, 95) * 1000), 1),
                                "max_ms": round(float(cs_all.max() * 1000), 1)}}
