"""Temp library for stateful_harden: instrumented fixed-U24 streaming runner (L=128, KV slice
W=128, A=24) exposing per-chunk streaming signals for collapse detection, plus data loaders and
whole single-shot helper. No repo edits; reuses stateful_validate/sv_lib + stateful_fix/fix_lib."""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HD = Path(__file__).resolve().parent
for _p in (HD, HD.parent / "stateful_fix", HD.parent / "stateful_validate"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import sv_lib as sv  # noqa: E402
import fix_lib as fx  # noqa: E402
cl = sv.cl


def set_log(name):
    sv._LOG_PATH = HD / name
    sv._LOG_PATH.write_text("", encoding="utf-8")


log = sv.log
save_json = sv.save_json


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def run_stream_signals(streamer, mel_norm, *, raw_mel=None, audio=None, Q=16, L=128, lookahead=24,
                       mask_mode="chunk_full", hide_lookahead_keys=False, cache_window=128,
                       collect_frames=False, decode=True):
    """Same schedule as fix_lib.run_stream (KV slice W=cache_window, L mask, lookahead A) with
    per-chunk instrumentation for collapse detection:
      - tokens_emitted per chunk, cumulative tokens
      - joiner stats per chunk: n_joins, n_blank_joins, mean softmax p(blank), mean logit margin
        (blank logit - max non-blank logit), max p(non-blank), frames advanced
      - encoder core-frame stats: L2 norm mean, abs mean, abs max
      - input energy proxies over the chunk's core audio: raw-mel max/mean, raw audio RMS/peak
    """
    mel = np.ascontiguousarray(mel_norm, dtype=np.float32)
    assert mel.ndim == 2 and mel.shape[0] == 128, mel.shape
    T_mel = int(mel.shape[1])
    T_expected = (T_mel + 7) // 8
    W = max(int(cache_window), int(L)) if (cache_window is not None and L is not None and L >= 0) else None
    conv_state = {f"conv_state_{k}": np.zeros((1, 1024, 4), dtype=np.float32) for k in range(cl.NL)}
    past = {}
    for k in range(cl.NL):
        past[f"past_key_{k}"] = np.zeros((1, 8, 128, 0), dtype=np.float32)
        past[f"past_value_{k}"] = np.zeros((1, 8, 0, 128), dtype=np.float32)
    tdt = streamer.tdt
    states = [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]
    dec_out, states = tdt.run_dec(cl.TDTDecoder.BLANK, states)
    tf = 0
    next_frame = 0
    n_frames = 0
    pieces = []
    trace = []
    joins_total = 0
    cache_len = 0
    past_len = 0
    frames = []
    rows = []
    utt_t0 = time.perf_counter()
    while cache_len < T_expected:
        pos_core = 8 * cache_len
        if cache_len == 0:
            start = 0; sub_start = 0
        else:
            start = pos_core - 8; sub_start = 1
        end = min(T_mel, pos_core + 8 * (Q + lookahead))
        window = mel[:, start:end]
        n_new = int(window.shape[1]) - (0 if sub_start == 0 else 8)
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
        enc_s = time.perf_counter() - t0
        d = dict(zip(streamer.out_names, outs))
        out = d["outputs"]
        assert out.shape == (1, 1024, E), (out.shape, E)
        chunk_frames = np.ascontiguousarray(out[0, :, :core].T)  # [core,1024]
        if collect_frames:
            frames.append(chunk_frames.copy())
        # ---- TDT decode with instrumentation
        t1 = time.perf_counter()
        cstart = n_frames
        n_frames += core
        emitted = []
        n_joins = 0; n_blank_joins = 0; sum_p_blank = 0.0; sum_margin = 0.0; max_p_nonblank = 0.0
        next_frame0 = next_frame
        if decode:
            while next_frame < n_frames:
                t = next_frame
                enc_f = np.ascontiguousarray(chunk_frames[t - cstart].reshape(1, 1024, 1))
                logits = tdt.join(enc_f, dec_out)
                joins_total += 1
                n_joins += 1
                probs = _softmax(logits)
                p_blank = float(probs[cl.TDTDecoder.BLANK])
                p_nonblank = float(probs[:cl.TDTDecoder.BLANK].max())
                margin = float(logits[cl.TDTDecoder.BLANK] - logits[:cl.TDTDecoder.BLANK].max())
                y = int(np.argmax(logits[:cl.TDTDecoder.VOCAB]))
                skip = int(np.argmax(logits[cl.TDTDecoder.VOCAB:cl.TDTDecoder.VOCAB + cl.TDTDecoder.N_DUR]))
                if y == cl.TDTDecoder.BLANK:
                    n_blank_joins += 1
                sum_p_blank += p_blank
                sum_margin += margin
                max_p_nonblank = max(max_p_nonblank, p_nonblank)
                if y != cl.TDTDecoder.BLANK:
                    piece = tdt.tokens[y]
                    pieces.append(piece)
                    rec = {"frame": int(t), "piece": piece, "t_s": (t + 1) * 0.08}
                    trace.append(rec)
                    emitted.append(rec)
                    dec_out, states = tdt.run_dec(y, states)
                    tf += 1
                if skip > 0:
                    tf = 0
                if tf >= cl.TDTDecoder.MAX_TOK:
                    tf = 0; skip = 1
                if y == cl.TDTDecoder.BLANK and skip == 0:
                    tf = 0; skip = 1
                next_frame = t + skip
        dec_s = time.perf_counter() - t1
        # ---- frame stats
        norms = np.linalg.norm(chunk_frames.astype(np.float64), axis=1)
        # ---- input energy over core audio / raw mel cols
        rm_max = rm_mean = a_rms = a_peak = None
        if raw_mel is not None:
            a0 = 8 * cache_len; a1 = min(raw_mel.shape[1], 8 * (cache_len + core))
            if a1 > a0:
                blk = raw_mel[:, a0:a1]
                rm_max = float(blk.max()); rm_mean = float(blk.mean())
        if audio is not None:
            s0 = cache_len * 8 * 160; s1 = min(len(audio), (cache_len + core) * 8 * 160)
            if s1 > s0:
                xb = np.asarray(audio[s0:s1], dtype=np.float64)
                a_rms = float(np.sqrt(np.mean(xb * xb))); a_peak = float(np.abs(xb).max())
        rows.append({
            "chunk": len(rows), "cache_len_before": cache_len, "core": core, "T_new": E,
            "cache_len_before_graph": past_len, "T_total": T_total,
            "audio_end_s": round((cache_len + core) * 0.08, 4),
            "tokens": len(emitted), "cum_tokens": len(pieces),
            "n_joins": n_joins, "n_blank_joins": n_blank_joins,
            "p_blank_mean": round(sum_p_blank / max(1, n_joins), 5),
            "margin_blank_mean": round(sum_margin / max(1, n_joins), 4),
            "p_nonblank_max": round(max_p_nonblank, 5),
            "frames_advanced": int(next_frame - next_frame0),
            "frame_norm_mean": round(float(norms.mean()), 4), "frame_norm_max": round(float(norms.max()), 4),
            "frame_abs_mean": round(float(np.abs(chunk_frames).mean()), 5),
            "raw_mel_max": rm_max, "raw_mel_mean": rm_mean, "audio_rms": a_rms, "audio_peak": a_peak,
            "enc_s": round(float(enc_s), 5), "dec_s": round(float(dec_s), 5),
        })
        # ---- update KV slice state
        keep = past_len + core
        if W is not None and keep > W:
            keep = W
        lo = past_len + core - keep; hi = past_len + core
        for k in range(cl.NL):
            csn = d[f"conv_state_next_{k}"]
            if csn.shape == (1, 1024, 4):
                conv_state[f"conv_state_{k}"] = csn
            pk = d[f"present_key_{k}"]; pv = d[f"present_value_{k}"]
            past[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, lo:hi])
            past[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, lo:hi, :])
        past_len = keep
        cache_len += core
        del feeds, outs, d
    assert cache_len == T_expected, (cache_len, T_expected)
    text = "".join(pieces).replace("\u2581", " ").strip()
    res = {
        "text": text, "raw": "".join(pieces), "frames": cache_len, "n_chunks": len(rows), "rows": rows,
        "n_tokens": len(pieces), "n_joins": joins_total, "trace": trace,
        "chunk_tokens": [r["tokens"] for r in rows],
        "enc_s": float(sum(r["enc_s"] for r in rows)), "dec_s": float(sum(r["dec_s"] for r in rows)),
        "wall_s": float(time.perf_counter() - utt_t0), "T_mel": T_mel, "audio_s": T_mel / 100.0,
    }
    if collect_frames:
        res["enc_frames"] = np.concatenate(frames, axis=0) if frames else np.zeros((0, 1024), np.float32)
    return res


def load_items(sel_json, tags=("long", "short")):
    """Load selected clips (by parquet index) from harden_sets.json with raw audio + raw mel + norm mel."""
    import pyarrow.parquet as pq
    data = json.loads((HD / "harden_sets.json").read_text(encoding="utf-8"))
    items = []
    for sname, fname in (("test-clean", "test.clean.parquet"), ("test-other", "test.other.parquet")):
        for tag in tags:
            wanted = {r["idx"]: r for r in data["sets"][sname][tag]}
            if not wanted:
                continue
            rows = sv._parquet_rows(fname, set(wanted), with_audio=True)
            for gi in sorted(wanted):
                x = rows[gi]["audio"]
                raw = sv.raw_logmel(x)
                items.append({"set": sname, "tag": f"{sname}_{tag}", "idx": gi, "ref": rows[gi]["text"],
                              "x": x, "raw": raw, "mel": sv.norm_pop(raw), "dur_s": len(x) / 16000.0})
    return items


def load_known_items():
    """Previously failing / special clips (test-clean rows): 1008,1533,1701,567,1029 (180-set),
    258 (60+30), 1455 (out-of-set, collapses under L128)."""
    rows = sv._parquet_rows("test.clean.parquet", {258, 567, 1008, 1029, 1455, 1533, 1701}, with_audio=True)
    items = []
    for gi in sorted(rows):
        x = rows[gi]["audio"]
        raw = sv.raw_logmel(x)
        items.append({"set": "test-clean", "tag": "known", "idx": gi, "ref": rows[gi]["text"],
                      "x": x, "raw": raw, "mel": sv.norm_pop(raw), "dur_s": len(x) / 16000.0})
    return items


def make_synthetic_items(base_item):
    """Silent / noise / silence-padded clips for detector FPR checks."""
    rng = np.random.default_rng(1234)
    out = []
    specs = [
        ("zeros_2s", np.zeros(int(2.0 * 16000), dtype=np.float32)),
        ("zeros_6s", np.zeros(int(6.0 * 16000), dtype=np.float32)),
        ("zeros_12s", np.zeros(int(12.0 * 16000), dtype=np.float32)),
        ("noise_lo_12s", (rng.standard_normal(int(12.0 * 16000)) * 1e-4).astype(np.float32)),
        ("noise_mid_12s", (rng.standard_normal(int(12.0 * 16000)) * 1e-3).astype(np.float32)),
        ("noise_hi_12s", (rng.standard_normal(int(12.0 * 16000)) * 1e-2).astype(np.float32)),
    ]
    for name, x in specs:
        raw = sv.raw_logmel(x)
        out.append({"set": "synthetic", "tag": "synthetic", "idx": 0, "name": name, "ref": "", "x": x,
                    "raw": raw, "mel": sv.norm_pop(raw), "dur_s": len(x) / 16000.0})
    # good speech with inserted 4 s silence at the start and in the middle
    x = base_item["x"]
    sil = np.zeros(int(4.0 * 16000), dtype=np.float32)
    for name, xa in (("speech_presil_4s", np.concatenate([sil, x])),
                     ("speech_midsil_4s", np.concatenate([x[:len(x) // 2], sil, x[len(x) // 2:]]))):
        xa = np.asarray(xa, dtype=np.float32)
        raw = sv.raw_logmel(xa)
        out.append({"set": "synthetic", "tag": "synthetic", "idx": 0, "name": name, "ref": base_item["ref"], "x": xa,
                    "raw": raw, "mel": sv.norm_pop(raw), "dur_s": len(xa) / 16000.0})
    return out
