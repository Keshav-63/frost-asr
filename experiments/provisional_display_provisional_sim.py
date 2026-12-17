#!/usr/bin/env python3
"""TEMP ONLY (no repo edits): dual-stream display-only provisional simulation.

Committed stream: fixed U24 (Q=16, A=24, L=128, W=128, chunk_full, running causal Welford).
Provisional stream(s): same audio, same shared ORT encoder session (Q=16 graph), run
sequentially per 100 ms audio tick AFTER the committed stream call, so the committed
stream never waits for the provisional stream on a tick.

Stages:
  smoke   : shortest Libri clip, baseline + dual M8 + dual U8 (sanity)
  main    : realtime-paced baseline, dual M8, dual U8 on 5 Libri + TV
  quality : unpaced WER/stability for U24/M8/U8/M4/A0 on main set + 4 extra long clips
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as w
import gc
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
OUT = TMP / "provisional_display"
OUT.mkdir(parents=True, exist_ok=True)
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
for _p in (str(TMP / "stateful_validate"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore", message="lookahead=.*experimental/unreliable.*")

import sv_lib as sv  # noqa: E402
from frost.stream.stateful_encoder import (  # noqa: E402
    StatefulParakeetEncoder, StatefulParakeetSession, TDTDecoder, build_encoder_session, resolve_model_paths,
)

TICK_SAMPLES = 1600       # 100 ms at 16 kHz
TICK_S = 0.1

BASE_CFG = {"name": "U24", "Q": 16, "A": 24, "L": 128, "W": 128, "hide": False}
PROV_CFGS = {
    "M8": {"name": "M8", "Q": 16, "A": 8, "L": 128, "W": 128, "hide": True},
    "U8": {"name": "U8", "Q": 16, "A": 8, "L": 128, "W": 128, "hide": False},
    "M4": {"name": "M4", "Q": 16, "A": 4, "L": 128, "W": 128, "hide": True},
    "A0": {"name": "A0", "Q": 16, "A": 0, "L": 128, "W": 128, "hide": True},
}
QUALITY_CFGS = [BASE_CFG, PROV_CFGS["M8"], PROV_CFGS["U8"], PROV_CFGS["M4"], PROV_CFGS["A0"]]

LOCK = TMP / "heavy_eval.lock"
LOCK_STALE_S = 15 * 60
_LOG_F = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_F is not None:
        with open(_LOG_F, "a", encoding="utf-8") as f:
            f.write(line + "\n")


class _MEM(ctypes.Structure):
    _fields_ = [("dwLength", w.DWORD), ("dwMemoryLoad", w.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_mb() -> tuple[int, int]:
    m = _MEM()
    m.dwLength = ctypes.sizeof(_MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullAvailPhys >> 20), int(m.ullAvailPageFile >> 20)


class HeavyLock:
    """mkdir lock with heartbeat (same protocol as combined_stream/eval_combined.py)."""

    def __init__(self) -> None:
        self.stop_evt = threading.Event()
        self.thread = None
        self.acquired = False

    def _lock_age(self):
        try:
            age = time.time() - LOCK.stat().st_mtime
            hb = LOCK / "hb"
            if hb.exists():
                age = min(age, time.time() - hb.stat().st_mtime)
            return age
        except FileNotFoundError:
            return None

    def _heartbeat_loop(self) -> None:
        while not self.stop_evt.wait(10.0):
            try:
                (LOCK / "hb").write_text(f"{time.time():.3f} {os.getpid()}\n", encoding="utf-8")
                os.utime(LOCK, None)
            except Exception:
                pass

    def acquire(self, max_wait_s: float = 20 * 60) -> None:
        t0 = time.time()
        last = 0.0
        while True:
            try:
                os.makedirs(LOCK)
                (LOCK / "hb").write_text(f"{time.time():.3f} {os.getpid()}\n", encoding="utf-8")
                self.acquired = True
                self.thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
                self.thread.start()
                ap, ae = mem_mb()
                log(f"lock acquired {LOCK} (mem avail phys/commit {ap}/{ae} MB)")
                return
            except FileExistsError:
                age = self._lock_age()
                if age is None:
                    continue
                if age > LOCK_STALE_S:
                    log(f"lock stale ({age:.0f}s > {LOCK_STALE_S}s), removing")
                    shutil.rmtree(LOCK, ignore_errors=True)
                    continue
                waited = time.time() - t0
                if waited > max_wait_s:
                    raise TimeoutError(f"could not acquire {LOCK} after {waited:.0f}s (holder age {age:.0f}s)")
                if time.time() - last > 15:
                    ap, ae = mem_mb()
                    log(f"waiting for heavy_eval.lock: holder hb age {age:.0f}s, waited {waited:.0f}s "
                        f"(mem phys/commit {ap}/{ae} MB)")
                    last = time.time()
                time.sleep(3)

    def release(self) -> None:
        if not self.acquired:
            return
        self.stop_evt.set()
        try:
            if self.thread is not None:
                self.thread.join(timeout=2.0)
            shutil.rmtree(LOCK, ignore_errors=True)
        finally:
            self.acquired = False
            log("lock released")


def wait_mem(need_phys_mb: int = 850, max_wait_s: float = 180.0) -> None:
    t0 = time.time()
    while True:
        ap, ae = mem_mb()
        if ap >= need_phys_mb:
            log(f"mem ok phys/commit avail {ap}/{ae} MB")
            return
        if time.time() - t0 > max_wait_s:
            log(f"mem still low after {max_wait_s:.0f}s: phys/commit {ap}/{ae} MB, trying anyway")
            return
        log(f"mem low: phys/commit {ap}/{ae} MB, waiting 5s")
        time.sleep(5)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _norm_item(it: dict) -> dict:
    if "audio" not in it:
        it["audio"] = it["x"]
    it["id"] = f"{it['set']}:{it['idx']}"
    return it


def load_main_items() -> list[dict]:
    items = [_norm_item(it) for it in sv.load_libri_raw(3, 2)]
    tv = _norm_item(sv.tv_item())
    items.append(tv)
    return items


def load_extra_long_items() -> list[dict]:
    want = {("test-clean", 436), ("test-clean", 1308), ("test-clean", 1744), ("test-other", 1468)}
    return [_norm_item(it) for it in sv.load_libri_raw(6, 4) if (it["set"], it["idx"]) in want]


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------
def make_session(enc_sess, tdt_dec: TDTDecoder, cfg: dict) -> StatefulParakeetSession:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        enc = StatefulParakeetEncoder(
            enc_sess, core_q=cfg["Q"], lookahead=cfg["A"], left_cache=cfg["L"], cache_window=cfg["W"],
            mask_mode="chunk_full", hide_lookahead_keys=cfg["hide"])
    return StatefulParakeetSession(enc, tdt_dec, normalizer="running")


def _chunk_event(ch, label: str, role: str, phase: str, wall_s: float, tick, step_alert=None) -> dict:
    toks = [{
        "index": int(t.index), "frame": int(t.frame), "token": int(t.token), "piece": str(t.piece),
        "t_s": round(float(t.t_s), 5), "lag_intrinsic_s": round(float(ch.audio_ready_s - t.t_s), 5),
    } for t in ch.tokens]
    return {
        "label": label, "role": role, "phase": phase, "tick": (int(tick) if tick is not None else None),
        "chunk": int(ch.chunk), "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
        "pos_core": int(ch.pos_core), "core": int(ch.core), "T_new": int(ch.T_new),
        "cache_len_before": int(ch.cache_len_before), "cache_len_after": int(ch.cache_len_after),
        "T_total": int(ch.T_total), "window_end_mel": int(ch.window_end_mel),
        "audio_ready_s": round(float(ch.audio_ready_s), 5),
        "enc_s": float(ch.enc_s), "dec_s": float(ch.dec_s),
        "enc_ms": round(float(ch.enc_s) * 1000.0, 3), "dec_ms": round(float(ch.dec_s) * 1000.0, 3),
        "proc_ms": round((float(ch.enc_s) + float(ch.dec_s)) * 1000.0, 3),
        "wall_s": round(float(wall_s), 5), "n_tokens": len(toks), "tokens": toks,
        "raw_mel_max": (round(float(ch.raw_mel_max), 4) if ch.raw_mel_max is not None else None),
        "speech_active": bool(ch.speech_active), "zero_token": (len(toks) == 0),
        "tokens_cumulative": int(ch.tokens_cumulative),
        "collapse_alert": step_alert,
    }


# ---------------------------------------------------------------------------
# realtime-paced scenario
# ---------------------------------------------------------------------------
def run_paced_scenario(item: dict, pairs: list[tuple[str, str, dict]], enc_sess, tdt_dec: TDTDecoder) -> dict:
    """pairs: [(label, role, cfg), ...]; the committed stream MUST be first."""
    sessions = {label: make_session(enc_sess, tdt_dec, cfg) for label, role, cfg in pairs}
    x = np.asarray(item["audio"], dtype=np.float32)
    N = int(len(x))
    n_ticks = int(math.ceil(N / float(TICK_SAMPLES)))
    evs = {label: [] for label, _, _ in pairs}
    tick_rows = []       # only ticks with >=1 chunk (all labels on those ticks)
    tick_totals = {label: {"n_ticks": 0, "feed_ms_sum": 0.0, "chunk_tick_feed_ms_sum": 0.0,
                           "nonchunk_tick_feed_ms_sum": 0.0, "max_nonchunk_feed_ms": 0.0,
                           "max_chunk_tick_feed_ms": 0.0} for label, _, _ in pairs}
    max_backlog_s = 0.0
    max_backlog_tick = -1
    t0 = time.perf_counter()
    for k in range(n_ticks):
        target = t0 + TICK_S * (k + 1)
        now = time.perf_counter()
        if target > now:
            time.sleep(target - now)
        seg = x[k * TICK_SAMPLES:(k + 1) * TICK_SAMPLES]
        tick_start_wall = time.perf_counter() - t0
        tick_recs = []
        any_chunk = False
        for label, role, cfg in pairs:
            tb = time.perf_counter()
            res = sessions[label].feed_audio(seg, 16000)
            ta = time.perf_counter()
            feed_ms = (ta - tb) * 1000.0
            tt = tick_totals[label]
            tt["n_ticks"] += 1
            tt["feed_ms_sum"] += feed_ms
            if res.chunks:
                any_chunk = True
                tt["chunk_tick_feed_ms_sum"] += feed_ms
                tt["max_chunk_tick_feed_ms"] = max(tt["max_chunk_tick_feed_ms"], feed_ms)
            else:
                tt["nonchunk_tick_feed_ms_sum"] += feed_ms
                tt["max_nonchunk_feed_ms"] = max(tt["max_nonchunk_feed_ms"], feed_ms)
            rec = {
                "tick": k, "label": label, "wall_before_s": round(tb - t0, 5), "wall_after_s": round(ta - t0, 5),
                "feed_ms": round(feed_ms, 3), "audio_s": round(float(res.audio_s), 5),
                "n_chunks": len(res.chunks), "chunk_ids": [int(c.chunk) for c in res.chunks],
                "n_tokens": [len(c.tokens) for c in res.chunks], "collapse_alert": res.collapse_alert,
            }
            for ch in res.chunks:
                evs[label].append(_chunk_event(ch, label, role, "feed", ta - t0, k))
            tick_recs.append(rec)
        wall_after_tick = time.perf_counter() - t0
        backlog = wall_after_tick - TICK_S * (k + 1)
        if backlog > max_backlog_s:
            max_backlog_s = backlog
            max_backlog_tick = k
        if any_chunk:
            tick_rows.append({"tick": k, "target_s": round(TICK_S * (k + 1), 4),
                              "tick_start_wall_s": round(tick_start_wall, 5),
                              "tick_end_wall_s": round(wall_after_tick, 5),
                              "backlog_s": round(backlog, 5), "streams": tick_recs})
    feed_end_wall = time.perf_counter() - t0

    finish_info = {}
    for label, role, cfg in pairs:
        sess = sessions[label]
        tb = time.perf_counter()
        fin = sess.finish()
        ta = time.perf_counter()
        phase = "finish" if role == "committed" else "finish_after_final"
        for ch in fin.chunks:
            evs[label].append(_chunk_event(ch, label, role, phase, ta - t0, None,
                                           step_alert=(fin.collapse_alert if role == "committed" else None)))
        chunks = list(sess.chunks)
        finish_info[label] = {
            "label": label, "role": role, "config": cfg,
            "wall_before_s": round(tb - t0, 5), "wall_after_s": round(ta - t0, 5),
            "finish_ms": round((ta - tb) * 1000.0, 3),
            "audio_s": round(float(sess.audio_s), 5),
            "text": sess.text, "raw": sess.raw,
            "provisional_text": sess.provisional_text,
            "streaming_raw": "".join(sess.pieces),
            "text_source": sess.text_source, "replaced_provisional": bool(fin.replaced_provisional),
            "collapse_flagged": bool(sess.collapse_flagged), "collapse_alert": sess.collapse_alert,
            "fallback_elapsed_s": (round(float(sess.fallback_elapsed_s), 4)
                                   if sess.fallback_elapsed_s is not None else None),
            "fallback_stats": sess.fallback_stats,
            "n_streaming_tokens": len(sess.tokens), "n_joins": int(sess.tdt.joins),
            "n_chunks": len(chunks),
            "chunk_grid": [{"chunk": int(c.chunk), "emitted_before": int(c.emitted_before),
                            "emitted_after": int(c.emitted_after), "core": int(c.core), "T_new": int(c.T_new),
                            "pos_core": int(c.pos_core), "audio_ready_s": round(float(c.audio_ready_s), 5),
                            "enc_s": float(c.enc_s), "dec_s": float(c.dec_s),
                            "n_tokens": len(c.tokens)} for c in chunks],
            "tokens": [{"index": int(t.index), "frame": int(t.frame), "token": int(t.token),
                        "piece": str(t.piece), "t_s": round(float(t.t_s), 5), "chunk": int(t.chunk),
                        "lag_intrinsic_s": round(float(t.lag_s), 5)} for t in sess.tokens],
            "chunk_token_counts": [len(c.tokens) for c in chunks],
        }
    wall_end = time.perf_counter() - t0
    return {
        "item_id": item["id"], "set": item["set"], "idx": int(item["idx"]), "ref": item["ref"],
        "audio_s": round(N / 16000.0, 5), "n_samples": N, "n_ticks": n_ticks,
        "feed_end_wall_s": round(feed_end_wall, 5), "wall_end_s": round(wall_end, 5),
        "max_backlog_s": round(max_backlog_s, 5), "max_backlog_tick": int(max_backlog_tick),
        "events": evs, "ticks_with_chunks": tick_rows, "tick_totals": tick_totals, "finish": finish_info,
    }


# ---------------------------------------------------------------------------
# unpaced quality / stability eval
# ---------------------------------------------------------------------------
def _chunk_detector_stats(chunks: list) -> dict:
    speech_chunks = [c for c in chunks if c.speech_active]
    zero_speech = [c for c in chunks if c.speech_active and len(c.tokens) == 0]
    run = 0
    max_run = 0
    max_run_end_chunk = None
    for c in chunks:
        if c.speech_active and len(c.tokens) == 0:
            run += 1
            if run > max_run:
                max_run = run
                max_run_end_chunk = int(c.chunk)
        else:
            run = 0
    speech_sec = float(sum(c.core * 0.08 for c in speech_chunks))
    return {
        "n_chunks": len(chunks), "n_speech_active_chunks": len(speech_chunks),
        "n_zero_token_chunks": int(sum(1 for c in chunks if len(c.tokens) == 0)),
        "n_zero_speech_chunks": len(zero_speech),
        "max_zero_speech_run": int(max_run), "max_zero_speech_run_end_chunk": max_run_end_chunk,
        "speech_sec": round(speech_sec, 3),
        "chunk_token_counts": [len(c.tokens) for c in chunks],
        "speech_active_flags": [bool(c.speech_active) for c in chunks],
    }


def eval_unpaced(item: dict, cfg: dict, enc_sess, tdt_dec: TDTDecoder) -> dict:
    sess = make_session(enc_sess, tdt_dec, cfg)
    x = np.asarray(item["audio"], dtype=np.float32)
    audio_s = len(x) / 16000.0
    t0 = time.perf_counter()
    st = sess.feed_audio(x, 16000)
    feed_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    fin = sess.finish()
    fin_wall = time.perf_counter() - t1
    wall = time.perf_counter() - t0
    chunks = list(sess.chunks)
    enc_s = float(sum(c.enc_s for c in chunks))
    dec_s = float(sum(c.dec_s for c in chunks))
    enc_ms = [float(c.enc_s) * 1000.0 for c in chunks]
    det = _chunk_detector_stats(chunks)
    streaming_text = sess.provisional_text
    streaming_raw = "".join(sess.pieces)
    n_tok = len(sess.tokens)
    return {
        "item_id": item["id"], "set": item["set"], "idx": int(item["idx"]), "ref": item["ref"],
        "cfg": cfg["name"], "audio_s": round(audio_s, 5), "T_mel": int(2 * int(round(audio_s * 100)) + 1),
        "feed_wall_s": round(feed_wall, 4), "finish_wall_s": round(fin_wall, 4), "wall_s": round(wall, 4),
        "enc_s": round(enc_s, 5), "dec_s": round(dec_s, 5),
        "enc_rtf": round(enc_s / audio_s, 5), "e2e_rtf": round((enc_s + dec_s) / audio_s, 5),
        "wall_rtf": round(wall / audio_s, 5),
        "chunk_ms_mean": (round(float(np.mean(enc_ms)), 2) if enc_ms else 0.0),
        "chunk_ms_p50": (round(float(np.median(enc_ms)), 2) if enc_ms else 0.0),
        "chunk_ms_p95": (round(float(np.percentile(enc_ms, 95)), 2) if enc_ms else 0.0),
        "chunk_ms_max": (round(float(max(enc_ms)), 2) if enc_ms else 0.0),
        "chunk_ms": [round(v, 2) for v in enc_ms],
        "chunk_T_new": [int(c.T_new) for c in chunks],
        "chunk_T_total": [int(c.T_total) for c in chunks],
        "chunk_core": [int(c.core) for c in chunks],
        "n_tokens": n_tok, "n_joins": int(sess.tdt.joins),
        "text_effective": sess.text, "raw_effective": sess.raw,
        "text_streaming": streaming_text, "raw_streaming": streaming_raw,
        "text_source": sess.text_source, "replaced_provisional": bool(fin.replaced_provisional),
        "provisional_text_effective": fin.provisional_text,
        "collapse_flagged": bool(sess.collapse_flagged), "collapse_alert": sess.collapse_alert,
        "fallback_elapsed_s": (round(float(sess.fallback_elapsed_s), 4)
                               if sess.fallback_elapsed_s is not None else None),
        "fallback_stats": sess.fallback_stats,
        "detector": det,
        "tokens": [{"index": int(t.index), "frame": int(t.frame), "token": int(t.token),
                    "piece": str(t.piece), "t_s": round(float(t.t_s), 5), "chunk": int(t.chunk),
                    "lag_intrinsic_s": round(float(t.lag_s), 5)} for t in sess.tokens],
    }


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def build_engine(threads: int, verbose: bool = False):
    paths = resolve_model_paths()
    log(f"building patched encoder session (lookahead_q=16, threads={threads}) + TDT sessions ...")
    t0 = time.perf_counter()
    enc_sess = build_encoder_session(paths.encoder, lookahead_q=16, threads=threads, verbose=verbose)
    tdt_dec = TDTDecoder(paths.model_dir, threads=threads, decoder=paths.decoder, joiner=paths.joiner,
                         tokens=paths.tokens)
    log(f"engine built in {time.perf_counter() - t0:.1f}s; mem phys/commit {mem_mb()} MB")
    return enc_sess, tdt_dec


def stage_smoke(enc_sess, tdt_dec, threads: int) -> None:
    log("loading data ...")
    items = load_main_items()
    short = min([it for it in items if it["set"] == "test-other"], key=lambda it: it["dur_s"])
    log(f"smoke item {short['id']} dur={short['dur_s']:.2f}s ref={short['ref']!r}")
    out = {"scenarios": {}}
    for tag, pairs in (
        ("baseline", [("committed", "committed", BASE_CFG)]),
        ("dual_M8", [("committed", "committed", BASE_CFG), ("prov", "provisional", PROV_CFGS["M8"])]),
        ("dual_U8", [("committed", "committed", BASE_CFG), ("prov", "provisional", PROV_CFGS["U8"])]),
    ):
        r = run_paced_scenario(short, pairs, enc_sess, tdt_dec)
        out["scenarios"][tag] = r
        fc = r["finish"]["committed"]
        log(f"smoke {tag}: wall={r['wall_end_s']:.2f}s max_backlog={r['max_backlog_s']:.3f}s "
            f"comm_text={fc['text']!r} n_tok={fc['n_streaming_tokens']} flagged={fc['collapse_flagged']}")
        if "prov" in r["finish"]:
            fp = r["finish"]["prov"]
            log(f"   prov: full_text={fp['provisional_text']!r} n_tok={fp['n_streaming_tokens']} "
                f"flagged={fp['collapse_flagged']}")
    eq_text = out["scenarios"]["baseline"]["finish"]["committed"]["text"] == out["scenarios"]["dual_M8"]["finish"]["committed"]["text"]
    eq_raw = out["scenarios"]["baseline"]["finish"]["committed"]["raw"] == out["scenarios"]["dual_M8"]["finish"]["committed"]["raw"]
    log(f"smoke committed equality baseline vs dual_M8: text={eq_text} raw={eq_raw}")
    (OUT / "smoke_raw.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    log("wrote smoke_raw.json")


def stage_main(enc_sess, tdt_dec, threads: int) -> None:
    log("loading data ...")
    items = load_main_items()
    log("main items:")
    for it in items:
        log(f"  {it['id']} dur={it['dur_s']:.2f}s words={len(it['ref'].split())} ref={it['ref'][:70]!r}")
    scenarios = {}
    scenario_specs = [
        ("baseline", [("committed", "committed", BASE_CFG)]),
        ("dual_M8", [("committed", "committed", BASE_CFG), ("prov", "provisional", PROV_CFGS["M8"])]),
        ("dual_U8", [("committed", "committed", BASE_CFG), ("prov", "provisional", PROV_CFGS["U8"])]),
    ]
    raw_out = {"configs": {"baseline": BASE_CFG, "prov_M8": PROV_CFGS["M8"], "prov_U8": PROV_CFGS["U8"]},
               "scenarios": {}}
    for tag, pairs in scenario_specs:
        log(f"=== scenario {tag} (realtime-paced, 100ms ticks, committed-first) ===")
        per_item = []
        for it in items:
            r = run_paced_scenario(it, pairs, enc_sess, tdt_dec)
            per_item.append(r)
            fc = r["finish"]["committed"]
            extra = ""
            if "prov" in r["finish"]:
                fp = r["finish"]["prov"]
                extra = (f" | prov_text={fp['provisional_text'][:55]!r} prov_flagged={fp['collapse_flagged']} "
                         f"prov_n_tok={fp['n_streaming_tokens']}")
            log(f"  {it['id']:22s} wall={r['wall_end_s']:.2f}s/{r['audio_s']:.2f}s backlog_max={r['max_backlog_s']:.3f}s "
                f"comm_chunks={fc['n_chunks']} comm_tok={fc['n_streaming_tokens']} comm_flag={fc['collapse_flagged']} "
                f"text={fc['text'][:55]!r}{extra}")
            # incremental save
            raw_out["scenarios"].setdefault(tag, {})[it["id"]] = r
            (OUT / "main_raw.json").write_text(json.dumps(raw_out, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"=== scenario {tag} done ===")
    log("wrote main_raw.json")


def stage_quality(enc_sess, tdt_dec, threads: int) -> None:
    log("loading data ...")
    main_items = load_main_items()
    extra_items = load_extra_long_items()
    log(f"quality main items={len(main_items)} extra_long={[ (it['id'], round(it['dur_s'],2)) for it in extra_items ]}")
    out = {"configs": {cfg["name"]: cfg for cfg in QUALITY_CFGS},
           "main": {}, "extra_long": {}}
    for cfg in QUALITY_CFGS:
        name = cfg["name"]
        log(f"=== unpaced quality main: {name} (Q={cfg['Q']} A={cfg['A']} hide={cfg['hide']}) ===")
        out["main"][name] = []
        for it in main_items:
            r = eval_unpaced(it, cfg, enc_sess, tdt_dec)
            out["main"][name].append(r)
            log(f"  {it['id']:22s} enc_rtf={r['enc_rtf']:.4f} chunk_ms mean/p95/max="
                f"{r['chunk_ms_mean']:.1f}/{r['chunk_ms_p95']:.1f}/{r['chunk_ms_max']:.1f} "
                f"tok={r['n_tokens']} flag={r['collapse_flagged']} alert={(r['collapse_alert'] or {}).get('reason')} "
                f"text={r['text_effective'][:60]!r} stream={r['text_streaming'][:60]!r}")
            (OUT / "quality_raw.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for cfg in (BASE_CFG, PROV_CFGS["M8"], PROV_CFGS["U8"]):
        name = cfg["name"]
        log(f"=== unpaced quality extra_long: {name} ===")
        out["extra_long"][name] = []
        for it in extra_items:
            r = eval_unpaced(it, cfg, enc_sess, tdt_dec)
            out["extra_long"][name].append(r)
            log(f"  {it['id']:22s} dur={it['dur_s']:.2f} enc_rtf={r['enc_rtf']:.4f} tok={r['n_tokens']} "
                f"flag={r['collapse_flagged']} alert={(r['collapse_alert'] or {}).get('reason')} "
                f"zero_speech={r['detector']['n_zero_speech_chunks']} max_zero_run={r['detector']['max_zero_speech_run']} "
                f"stream={r['text_streaming'][:60]!r}")
            (OUT / "quality_raw.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    log("wrote quality_raw.json")


def main(argv=None) -> int:
    global _LOG_F
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["smoke", "main", "quality", "all"], default="smoke")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--verbose-build", action="store_true")
    ap.add_argument("--no-lock", action="store_true", help="for local debug only")
    args = ap.parse_args(argv)
    _LOG_F = OUT / f"run_{args.stage}.log"
    _LOG_F.write_text("", encoding="utf-8")
    lock = HeavyLock()
    enc_sess = None
    tdt_dec = None
    try:
        if not args.no_lock:
            lock.acquire()
        wait_mem()
        log(f"threads={args.threads} stage={args.stage}")
        enc_sess, tdt_dec = build_engine(args.threads, verbose=args.verbose_build)
        if args.stage == "smoke":
            stage_smoke(enc_sess, tdt_dec, args.threads)
        elif args.stage == "main":
            stage_main(enc_sess, tdt_dec, args.threads)
        elif args.stage == "quality":
            stage_quality(enc_sess, tdt_dec, args.threads)
        elif args.stage == "all":
            stage_main(enc_sess, tdt_dec, args.threads)
            stage_quality(enc_sess, tdt_dec, args.threads)
        log("stage complete")
        return 0
    except Exception:
        log("EXCEPTION:\n" + traceback.format_exc())
        return 1
    finally:
        try:
            del enc_sess, tdt_dec
            gc.collect()
        except Exception:
            pass
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
