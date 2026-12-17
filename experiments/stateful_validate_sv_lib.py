"""Temp shared library for stateful streaming validation (U24/U16): data loaders,
causal normalization variants, evaluation helper, timed run_lookahead (copied from
combined_lib.CombinedStreamer.run_lookahead + wall-clock/trace capture only), pacing
simulation. No repo edits; big models stay in memory bytes. Lock helpers are reused
from eval_combined (shared heavy_eval.lock, stale timeout + heartbeat).
"""
from __future__ import annotations

import gc
import io
import json
import math
import os
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
SV = TMP / "stateful_validate"
CS = TMP / "combined_stream"
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
for _p in (str(CS), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combined_lib as cl  # noqa: E402
import eval_lookahead as el  # noqa: E402
import eval_combined as ec  # noqa: E402
from frost.wer import corpus_wer, corpus_cer, wer, cer, normalize  # noqa: E402
from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel  # noqa: E402

FB = librosa_fb(128)
_LOG_PATH: Path | None = None


def set_log(name: str):
    global _LOG_PATH
    _LOG_PATH = SV / name
    _LOG_PATH.write_text("", encoding="utf-8")


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_PATH is not None:
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ============================ data ============================

def read16(path) -> np.ndarray:
    """Same as experiments/causal_mask_eval.py read16: int16/32768 mono first channel,
    resample to 16k if needed."""
    with wave.open(str(path)) as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def raw_logmel(x: np.ndarray) -> np.ndarray:
    """sherpa 128-mel log-mel BEFORE per-feature normalization (the causal raw frontend)."""
    return sherpa_logmel(np.asarray(x, dtype=np.float32), fb=FB, normalize="none")


def norm_pop(raw: np.ndarray) -> np.ndarray:
    """Whole-utterance per-feature population norm (exactly combined_lib.mel_frontend)."""
    mean = raw.mean(axis=1, keepdims=True)
    var = raw.var(axis=1, keepdims=True)
    return ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)


def mel_frontend(x: np.ndarray) -> np.ndarray:
    return norm_pop(raw_logmel(x))


def tv_item() -> dict:
    ref = json.loads((REPO / "results/parakeet06b_v2_local.json").read_text(encoding="utf-8"))["testing_video_text"]
    x = read16(REPO / "testing_video_english_16k.wav")
    raw = raw_logmel(x)
    return {"set": "tv", "idx": 0, "ref": ref, "raw": raw, "mel": norm_pop(raw), "audio": x,
            "dur_s": len(x) / 16000.0, "n_samples": int(len(x))}


def monsoon_items() -> list[dict]:
    base = TMP / "monsoon"
    refs = {r["id"]: r["text"] for r in json.loads((base / "refs.json").read_text(encoding="utf-8-sig"))}
    wavs6 = sorted(base.glob("*.wav"))[:6]
    out = []
    for i, w in enumerate(wavs6):
        ref = refs.get(w.stem, "")
        assert ref, w.stem
        x = read16(w)
        raw = raw_logmel(x)
        out.append({"set": "monsoon6", "idx": i, "id": w.stem, "ref": ref, "raw": raw, "mel": norm_pop(raw),
                    "audio": x, "dur_s": len(x) / 16000.0, "n_samples": int(len(x))})
    return out


def _parquet_rows(parquet_name: str, wanted_indices: set[int], with_audio: bool = True):
    """Stream parquet batches; return {idx: {...}} for wanted_indices."""
    import pyarrow.parquet as pq
    import soundfile as sf

    path = cl.LIBRI_DIR / parquet_name
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    maxw = max(wanted_indices)
    cols = ["audio", "text"]
    out = {}
    g = 0
    for batch in pf.iter_batches(batch_size=8, columns=cols):
        audios = batch.column("audio").to_pylist()
        texts = batch.column("text").to_pylist()
        for j in range(len(texts)):
            gi = g + j
            if gi in wanted_indices:
                rec = {"idx": gi, "text": texts[j]}
                if with_audio:
                    raw = audios[j]
                    b = raw["bytes"] if isinstance(raw, dict) else raw
                    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
                    if x.ndim > 1:
                        x = x[:, 0]
                    assert sr == 16000, sr
                    rec["audio"] = np.asarray(x, dtype=np.float32)
                out[gi] = rec
        g += len(texts)
        if g > maxw:
            break
    return out


def _stride_indices(total: int, n: int) -> list[int]:
    stride = max(1, total // n)
    idx = []
    i = 0
    while len(idx) < n and i < total:
        idx.append(i)
        i += stride
    return idx


def libri_indices(clean_n: int, other_n: int) -> dict[str, list[int]]:
    """Exact same stride subset as combined_lib.load_libri_mels / bench_libri.py:
    clean_n=60 -> stride 43, clean_n=120 -> stride 21; other_n=30 -> stride 97, 60 -> 48."""
    import pyarrow.parquet as pq
    out = {}
    for sname, fname, n in (("test-clean", "test.clean.parquet", clean_n), ("test-other", "test.other.parquet", other_n)):
        total = pq.ParquetFile(cl.LIBRI_DIR / fname).metadata.num_rows
        out[sname] = _stride_indices(total, n)
    return out


def load_libri_raw(clean_n: int = 60, other_n: int = 30) -> list[dict]:
    """Rows with raw audio + raw log-mel (not normalized) for the stride subset."""
    idxs = libri_indices(clean_n, other_n)
    items = []
    for sname, fname, n in (("test-clean", "test.clean.parquet", clean_n), ("test-other", "test.other.parquet", other_n)):
        rows = _parquet_rows(fname, set(idxs[sname]), with_audio=True)
        for gi in sorted(rows):
            r = rows[gi]
            x = r["audio"]
            raw = raw_logmel(x)
            items.append({"set": sname, "idx": gi, "ref": r["text"], "x": x, "raw": raw,
                          "mel": norm_pop(raw), "dur_s": len(x) / 16000.0, "n_samples": int(len(x))})
    return items


# ============================ calibration / causal normalizers ============================

CALIB_PATH = SV / "calib_norm.json"


def get_calib(force: bool = False) -> dict:
    """Fixed global per-feature mean/std constants:
      - calib: pooled raw log-mel stats over 30 held-out test-clean clips (indices not in the
        60-set (stride 43) nor the 120-set (stride 21)).
      - tv: pooled raw log-mel stats over testing_video_english_16k.wav (TV-calibrated vector).
    """
    if CALIB_PATH.exists() and not force:
        return json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    import pyarrow.parquet as pq
    total = pq.ParquetFile(cl.LIBRI_DIR / "test.clean.parquet").metadata.num_rows
    cand = [i for i in range(1, total) if (i % 21 != 0) and (i % 43 != 0)]
    # spread across the set: take every (len(cand)//30)th candidate
    step = max(1, len(cand) // 30)
    cal_idx = cand[::step][:30]
    rows = _parquet_rows("test.clean.parquet", set(cal_idx), with_audio=True)
    n = 0.0
    mean = np.zeros(128)
    M2 = np.zeros(128)
    for gi in sorted(rows):
        raw = raw_logmel(rows[gi]["audio"]).astype(np.float64)
        n, mean, M2 = _welford(n, mean, M2, raw)
    var = M2 / n
    out = {"calib": {"n_frames": int(n), "clips_idx": cal_idx, "mean": mean.tolist(), "std": np.sqrt(var).tolist(),
                     "var": var.tolist(), "source": "30 held-out LibriSpeech test-clean clips (stride 43 offset, not in 60/120 sets)"}}
    tv = tv_item()
    raw = tv["raw"].astype(np.float64)
    mu = raw.mean(axis=1)
    var = raw.var(axis=1)
    out["tv"] = {"n_frames": int(raw.shape[1]), "mean": mu.tolist(), "std": np.sqrt(var).tolist(), "var": var.tolist(),
                 "source": "testing_video_english_16k.wav pooled raw log-mel"}
    CALIB_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _welford(n, mean, M2, x):
    """Combine running per-feature stats (population M2) with a new block x [128, m]."""
    m = x.shape[1]
    cm = x.mean(axis=1)
    cM2 = ((x - cm[:, None]) ** 2).sum(axis=1)
    if n <= 0:
        return float(m), cm, cM2
    delta = cm - mean
    n_new = n + m
    mean_new = mean + delta * (m / n_new)
    M2_new = M2 + cM2 + delta ** 2 * (n * m / n_new)
    return float(n_new), mean_new, M2_new


def normalize_mel(raw: np.ndarray, mode: str, ctx: dict | None = None, block: int = 128,
                  alpha: float = 0.25, floor: float = 0.05, n0: float = 128.0) -> np.ndarray:
    """Per-feature mel normalizer applied to raw log-mel [128, T].

    Chunk = block raw mel frames = 8*16 = 128 frames = 1.28 s audio at Q=16 (tail = remainder).
    Modes:
      whole       : whole-utterance per-feature population mean/std (reference, non-causal)
      cum         : Welford cumulative stats over blocks seen so far; block b normalized with
                    stats up to and including block b (block 0 -> own stats)
      cum_floor   : cum with std floored at `floor` (avoid divide-by-tiny-std on silence)
      cum_prior   : cum initialized with calibration stats as n0 pseudo-frames
      fixed_calib : fixed per-feature constants from held-out clean speech calibration
      fixed_tv    : fixed per-feature constants from TV audio
      fixed_first : per-utt constants = stats of first block (first 1.28 s), frozen
      ema         : running EMA of per-block mean/var (alpha per 1.28 s block; block 0 own stats)
    """
    raw = np.asarray(raw, dtype=np.float32)
    B, T = raw.shape
    if mode == "whole":
        return norm_pop(raw)
    x = raw.astype(np.float64)
    out = np.empty((B, T), dtype=np.float64)
    if mode in ("fixed_calib", "fixed_tv"):
        assert ctx is not None, mode
        key = "calib" if mode == "fixed_calib" else "tv"
        mu = np.asarray(ctx[key]["mean"], dtype=np.float64)
        sd = np.asarray(ctx[key]["std"], dtype=np.float64)
        return ((x - mu[:, None]) / (sd[:, None] + 1e-5)).astype(np.float32)
    if mode in ("cum", "cum_floor", "cum_prior"):
        n = 0.0
        mean = np.zeros(B)
        M2 = np.zeros(B)
        if mode == "cum_prior":
            assert ctx is not None
            mean = np.asarray(ctx["calib"]["mean"], dtype=np.float64).copy()
            M2 = np.asarray(ctx["calib"]["var"], dtype=np.float64) * float(n0)
            n = float(n0)
        for a in range(0, T, block):
            b = min(T, a + block)
            blk = x[:, a:b]
            n, mean, M2 = _welford(n, mean, M2, blk)
            sd = np.sqrt(np.maximum(M2 / n, 0.0))
            if mode == "cum_floor":
                sd = np.maximum(sd, floor)
            out[:, a:b] = (blk - mean[:, None]) / (sd[:, None] + 1e-5)
        return out.astype(np.float32)
    if mode == "fixed_first":
        mu = None
        sd = None
        for a in range(0, T, block):
            b = min(T, a + block)
            blk = x[:, a:b]
            if mu is None:
                mu = blk.mean(axis=1)
                sd = blk.std(axis=1)
            out[:, a:b] = (blk - mu[:, None]) / (sd[:, None] + 1e-5)
        return out.astype(np.float32)
    if mode == "ema":
        emu = None
        evar = None
        for a in range(0, T, block):
            b = min(T, a + block)
            blk = x[:, a:b]
            cm = blk.mean(axis=1)
            cv = blk.var(axis=1)
            if emu is None:
                emu = cm.copy()
                evar = cv.copy()
            else:
                emu = alpha * cm + (1.0 - alpha) * emu
                evar = alpha * cv + (1.0 - alpha) * evar
            out[:, a:b] = (blk - emu[:, None]) / (np.sqrt(np.maximum(evar, 0.0))[:, None] + 1e-5)
        return out.astype(np.float32)
    raise ValueError(f"unknown norm mode {mode}")


# ============================ configs / evaluation ============================

CFG = {
    "U24": {"label": "LK_Q16_L32_chunkfull_A24_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full",
            "lookahead": 24, "hide": False},
    "U16": {"label": "LK_Q16_L32_chunkfull_A16_vis", "Q": 16, "L": 32, "mask_mode": "chunk_full",
            "lookahead": 16, "hide": False},
}


def evaluate_items(streamer, tdt, items, cfg, label, heartbeat_cb=None, norm_mode=None, calib=None,
                   parity=True, progress_every=10):
    """Evaluate one config on items grouped by 'set'. If norm_mode is set, each item's raw log-mel
    is normalized explicitly with cl.normalize_mel(raw, norm_mode, calib) right before streaming."""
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
            tn0 = time.perf_counter()
            if norm_mode is not None:
                mel = normalize_mel(r["raw"], norm_mode, calib) if not callable(norm_mode) else norm_mode(r["raw"], calib)
            else:
                mel = r["mel"]
            norm_s = time.perf_counter() - tn0
            collect = bool(parity and i == 0)
            t0 = time.perf_counter()
            res = streamer.run_lookahead(mel, Q=cfg["Q"], L=cfg["L"], mask_mode=cfg["mask_mode"], decode=True,
                                         collect_frames=collect, lookahead=cfg["lookahead"],
                                         hide_lookahead_keys=cfg["hide"])
            wall = time.perf_counter() - t0
            chunk_s = [x["enc_s"] for x in res["rows"]]
            all_chunk_s.extend(chunk_s)
            par = None
            if collect:
                frames = res.pop("enc_frames")
                btext, bjoins = cl.batch_tdt(tdt, frames)
                par = {"incremental_equals_batch": bool(res["text"] == btext), "batch_joins": int(bjoins)}
                assert par["incremental_equals_batch"], (sname, i, res["text"], btext)
            u = {
                "set": sname, "idx": r["idx"], "dur_s": round(r["dur_s"], 4), "T_mel": int(mel.shape[1]),
                "frames": int(res["frames"]), "n_chunks": int(res["n_chunks"]),
                "enc_s": round(res["enc_s"], 5), "dec_s": round(res["dec_s"], 5), "wall_s": round(wall, 5),
                "norm_s": round(norm_s, 5),
                "n_tokens": int(res["n_tokens"]), "n_joins": int(res["n_joins"]),
                "chunk_s": [round(x, 5) for x in chunk_s],
                "chunk_T_new": [int(x["T_new"]) for x in res["rows"]],
                "chunk_core": [int(x["core"]) for x in res["rows"]],
                "chunk_T_total": [int(x["T_total"]) for x in res["rows"]],
                "parity": par, "ref": r["ref"], "hyp": res["text"],
            }
            utts.append(u)
            if (i + 1) % progress_every == 0 or i == 0:
                log(f"  {label} {sname} {i+1}/{len(rows)}: enc_s={res['enc_s']:.3f} chunks={res['n_chunks']} "
                    f"tokens={res['n_tokens']} norm_s={norm_s:.4f}")
        refs = [u["ref"] for u in utts]
        hyps = [u["hyp"] for u in utts]
        audio_s = sum(u["dur_s"] for u in utts)
        enc_s = sum(u["enc_s"] for u in utts)
        dec_s = sum(u["dec_s"] for u in utts)
        wall_s = sum(u["wall_s"] for u in utts)
        cs = np.array([x for u in utts for x in u["chunk_s"]], dtype=np.float64)
        summary = {
            "n": len(utts), "wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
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
            "norm_s_mean_per_utt_ms": round(float(np.mean([u["norm_s"] for u in utts]) * 1000), 2),
            "parity_first_utt": utts[0]["parity"],
        }
        per_set[sname] = {"summary": summary, "utts": utts}
        log(f"  >>> {label} {sname}: n={summary['n']} WER {summary['wer']:.4f} CER {summary['cer']:.4f} "
            f"enc_rtf {summary['enc_rtf']:.4f} e2e_rtf {summary['end2end_rtf']:.4f} "
            f"chunk ms mean/p50/p95/max {summary['chunk_s_mean_ms']}/{summary['chunk_s_p50_ms']}/"
            f"{summary['chunk_s_p95_ms']}/{summary['chunk_s_max_ms']} chunks={summary['n_chunks']}")
    cs_all = np.array(all_chunk_s, dtype=np.float64)
    return {"label": label, "config": cfg, "norm_mode": norm_mode if isinstance(norm_mode, str) else "custom",
            "sets": per_set,
            "overall_chunk_s": {"mean_ms": round(float(cs_all.mean() * 1000), 1),
                                "p50_ms": round(float(np.median(cs_all) * 1000), 1),
                                "p95_ms": round(float(np.percentile(cs_all, 95) * 1000), 1),
                                "max_ms": round(float(cs_all.max() * 1000), 1)}}


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


# ============================ whole single-shot (matched manual harness) ============================

def run_whole_single_shot(streamer, tdt, mel_norm):
    """One-shot full-utterance encode on the combined graph (cache_len=0, all-False mask,
    sub_start=0) = original encoder single-shot; batch greedy TDT."""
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
    enc_s = time.perf_counter() - t0
    d = dict(zip(streamer.out_names, outs))
    out = d["outputs"]
    assert out.shape == (1, 1024, T_expected), (out.shape, T_expected)
    frames = np.ascontiguousarray(out[0].T)
    t1 = time.perf_counter()
    text, joins = cl.batch_tdt(tdt, frames)
    dec_s = time.perf_counter() - t1
    return {"text": text, "enc_s": float(enc_s), "dec_s": float(dec_s), "frames": T_expected,
            "n_joins": int(joins), "audio_s": T_mel / 100.0}


# ============================ sherpa direct baseline ============================

def sherpa_baseline(items, threads=2):
    """Whole-file sherpa OfflineRecognizer (same call as experiments/causal_mask_eval.py)."""
    import sherpa_onnx
    d = cl.MODEL_DIR
    t0 = time.time()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner.int8.onnx"),
        num_threads=threads, decoding_method="greedy_search", provider="cpu",
        sample_rate=16000, feature_dim=128, model_type="nemo_transducer")
    load_s = time.time() - t0
    per_set = {}
    set_names = []
    for it in items:
        if it["set"] not in set_names:
            set_names.append(it["set"])
    for sname in set_names:
        rows = [it for it in items if it["set"] == sname]
        utts = []
        for r in rows:
            x = r["audio"]
            s = rec.create_stream()
            s.accept_waveform(16000, x)
            t1 = time.time()
            rec.decode_stream(s)
            dt = time.time() - t1
            hyp = s.result.text.strip()
            utts.append({"set": sname, "idx": r["idx"], "dur_s": round(len(x) / 16000.0, 4),
                         "decode_s": round(dt, 4), "ref": r["ref"], "hyp": hyp})
            log(f"  sherpa {sname} [{r['idx']}] dur={len(x)/16000:.2f}s dt={dt:.2f}s hyp={hyp[:80]!r}")
        refs = [u["ref"] for u in utts]
        hyps = [u["hyp"] for u in utts]
        audio_s = sum(u["dur_s"] for u in utts)
        dec_s = sum(u["decode_s"] for u in utts)
        summary = {"n": len(utts), "wer": round(corpus_wer(refs, hyps), 4), "cer": round(corpus_cer(refs, hyps), 4),
                   "audio_s": round(audio_s, 2), "decode_s": round(dec_s, 2), "rtf": round(dec_s / audio_s, 4)}
        per_set[sname] = {"summary": summary, "utts": utts}
        log(f"  >>> sherpa {sname}: {summary}")
    del rec
    gc.collect()
    return {"load_s": round(load_s, 1), "threads": threads, "sets": per_set}


# ============================ timed run_lookahead (instrumentation copy) ============================

def run_lookahead_timed(streamer, mel_norm, Q=16, L=32, mask_mode="chunk_full", lookahead=24,
                        hide_lookahead_keys=False):
    """Copy of combined_lib.CombinedStreamer.run_lookahead with wall-clock timestamps and
    per-token capture added (only the timing/trace additions differ; verified to reproduce
    the original transcript). Returns rows with chunk wall times and tokens with frames."""
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    assert mel.ndim == 2 and mel.shape[0] == 128, mel.shape
    T_mel = int(mel.shape[1])
    T_expected = (T_mel + 7) // 8
    conv_state = {f"conv_state_{k}": np.zeros((1, 1024, 4), dtype=np.float32) for k in range(cl.NL)}
    past = {}
    for k in range(cl.NL):
        past[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        past[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    cache_len = 0
    dec = cl.IncrementalTDT(streamer.tdt)
    rows = []
    utt_t0 = time.perf_counter()
    while cache_len < T_expected:
        pos_core = 8 * cache_len
        if cache_len == 0:
            start = 0
            sub_start = 0
        else:
            start = pos_core - 8
            sub_start = 1
        end = min(T_mel, pos_core + 8 * (Q + lookahead))
        window = mel[:, start:end]
        n_new = int(window.shape[1]) - (0 if sub_start == 0 else 8)
        E = int(math.ceil(window.shape[1] / 8.0)) - sub_start
        core = min(Q, E, T_expected - cache_len)
        T_total = cache_len + E
        mask = cl.make_mask(E, cache_len, L, mask_mode)
        if hide_lookahead_keys and E > core:
            mask = mask.copy()
            mask[:, :, :, cache_len + core:] = True
        feeds = {
            "audio_signal": np.ascontiguousarray(window[None].astype(np.float32)),
            "length": np.array([window.shape[1]], dtype=np.int64),
            "sub_start": np.array([sub_start], dtype=np.int64),
            "attn_mask": mask,
            "cache_len": np.array(cache_len, dtype=np.int64),
        }
        feeds.update(conv_state)
        feeds.update(past)
        tw0 = time.perf_counter()
        t0 = time.perf_counter()
        outs = streamer.sess.run(None, feeds)
        dt = time.perf_counter() - t0
        d = dict(zip(streamer.out_names, outs))
        out = d["outputs"]
        assert out.shape == (1, 1024, E), (out.shape, E)
        chunk_frames = np.ascontiguousarray(out[0, :, :core].T)
        t1 = time.perf_counter()
        ntr0 = len(dec.trace)
        emitted = dec.feed(chunk_frames)
        ddt = time.perf_counter() - t1
        tw1 = time.perf_counter()
        new_trace = dec.trace[ntr0:]
        keep = cache_len + core
        for k in range(cl.NL):
            csn = d[f"conv_state_next_{k}"]
            if csn.shape == (1, 1024, 4):
                conv_state[f"conv_state_{k}"] = csn
            pk = d[f"present_key_{k}"]
            pv = d[f"present_value_{k}"]
            past[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, :keep])
            past[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, :keep, :])
        rows.append({
            "chunk": len(rows), "mel_pos": pos_core, "sub_start": sub_start,
            "mel_new": n_new, "mel_window": int(window.shape[1]), "window_end_mel": int(end),
            "start_mel": int(start),
            "T_new": E, "core": core, "cache_len_before": cache_len, "T_total": T_total,
            "enc_s": float(dt), "dec_s": float(ddt), "chunk_wall_s": float(tw1 - tw0),
            "wall_start_s": float(tw0 - utt_t0), "wall_end_s": float(tw1 - utt_t0),
            "tokens": [{"frame": int(rec["frame"]), "piece": rec["piece"]} for rec in new_trace],
        })
        cache_len += core
        del feeds, outs, d
    assert cache_len == T_expected, (cache_len, T_expected)
    return {"text": dec.text, "raw": dec.raw, "frames": cache_len, "n_chunks": len(rows), "rows": rows,
            "n_tokens": len(dec.trace), "n_joins": dec.joins, "wall_s": float(time.perf_counter() - utt_t0),
            "T_mel": T_mel, "audio_s": T_mel / 100.0}


def simulate_latency(timed, dur_s, chunk_arrival_s=1.28, chunk_mel=128):
    """Real-time pacing simulation from measured per-chunk wall durations.

    Arrival model: audio arrives in bursts every chunk_arrival_s seconds (1.28 s = 128 mel frames),
    burst k (k=1,2,...) at wall time k*1.28 carries frames [(k-1)*128, k*128). Call j needs audio
    through window_end_mel frames; burst-ready time = 1.28*ceil(window_end_mel/128). Processing is
    sequential: start=max(ready, prev_finish), finish=start+chunk_wall_s. Continuous-arrival variant
    uses ready=window_end_mel/100 (audio arrives continuously at 1x).
    Token frame t covers audio [0.08*t, 0.08*(t+1)] -> frame_end = 0.08*(t+1).
    """
    prev_fin_b = 0.0
    prev_fin_c = 0.0
    chunk_rows = []
    tok_rows = []
    for r in timed["rows"]:
        we = r["window_end_mel"]
        ready_b = math.ceil(we / chunk_mel) * chunk_arrival_s
        ready_c = we / 100.0
        start_b = max(ready_b, prev_fin_b)
        fin_b = start_b + r["chunk_wall_s"]
        start_c = max(ready_c, prev_fin_c)
        fin_c = start_c + r["chunk_wall_s"]
        prev_fin_b, prev_fin_c = fin_b, fin_c
        # audio arrived at emission under burst model: min(dur, 1.28*floor(fin_b/1.28)) (arrival at 1.28,2.56,...)
        arr_at_emit = min(dur_s, chunk_arrival_s * math.floor(fin_b / chunk_arrival_s + 1e-9))
        chunk_rows.append({
            "chunk": r["chunk"], "cache_len_before": r["cache_len_before"], "core": r["core"],
            "T_new": r["T_new"], "window_end_mel": we, "window_end_s": round(we / 100.0, 4),
            "ready_burst_s": round(ready_b, 4), "ready_cont_s": round(ready_c, 4),
            "finish_burst_s": round(fin_b, 4), "finish_cont_s": round(fin_c, 4),
            "chunk_wall_ms": round(r["chunk_wall_s"] * 1000, 1),
            "enc_ms": round(r["enc_s"] * 1000, 1), "dec_ms": round(r["dec_s"] * 1000, 1),
            "audio_arrived_at_emission_s": round(arr_at_emit, 4),
            "backlog_s": round(max(0.0, fin_b - ready_b), 4),
            "n_tokens": len(r["tokens"]),
        })
        for tk in r["tokens"]:
            fe = 0.08 * (tk["frame"] + 1)
            tok_rows.append({
                "chunk": r["chunk"], "frame": tk["frame"], "piece": tk["piece"],
                "frame_end_s": round(fe, 4),
                "lag_window_s": round(we / 100.0 - fe, 4),          # intrinsic lookahead window - frame end
                "lag_cont_s": round(fin_c - fe, 4),                  # continuous arrival: wall emission - frame end
                "lag_burst_s": round(fin_b - fe, 4),                 # burst arrival: wall emission - frame end
                "lag_avail_s": round(arr_at_emit - fe, 4),           # audio time available at emission - frame end
            })
    return {"chunks": chunk_rows, "tokens": tok_rows}


def pctl(vals, q):
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 3)


def stat_summary(vals):
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "p50": round(float(np.median(a)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3),
            "min": round(float(a.min()), 3)}
