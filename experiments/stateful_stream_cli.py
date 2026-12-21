#!/usr/bin/env python3
"""Realtime-paced file simulator for the stateful streaming Parakeet encoder.

Feeds a 16 kHz mono WAV through ``StatefulParakeetSession`` (state-cached KV +
conv/subsampling cache + conv/attention lookahead schedule, incremental greedy
TDT) and prints each token the moment it commits, with its audio-clock
timestamp ``[t=...]``.  In realtime mode audio is fed in 10 ms quanta paced to
the wall clock by default; ``--no-realtime`` feeds everything as fast as
possible (tests / parity harness).  No microphone needed.

Examples
--------
    python experiments/stateful_stream_cli.py testing_video_english_16k.wav
    python experiments/stateful_stream_cli.py clip.wav --no-realtime --norm utterance --json out.json

Notes
-----
* Default config is the fixed **U24** (Q=16 core, A=24 attention lookahead, L=128
  left attention window, W=128 bounded KV cache kept as past; verified in
  ``docs/STATEFUL_FIX_REPORT.md``: Libri 180 clean/other WER 2.46/3.31,
  Libri 60+30 2.63/3.13, TV 3.66/1.00, Monsoon6 6.38/2.43, enc RTF ~0.24).
* ``--config U16`` is a **legacy, experimental, unreliable** preset kept only
  to reproduce old experiments: A=16 lookahead collapses on several 10-20 s
  clips even with L=128; it prints a warning.  Use U24.
* ``--norm running`` (default, causal Welford per-feature stats) is the live
  default.  ``--norm utterance`` reproduces the validation/fix harness
  normalization (non-causal; audio is buffered until ``finish()``) and is the
  mode to use when comparing transcripts against
  ``docs/STATEFUL_FIX_REPORT.md`` / ``results/stateful_encoder_fix_parity.json``.
* ``[t=...]`` is the audio-clock time needed to produce the chunk's mel window
  (``chunk.audio_ready_s``), i.e. when the chunk can commit in a real stream.
  Tokens commit ~1.9-3.1 s (U24) behind the audio clock.  A token's own audio
  end time is ``(frame+1)*0.08 s`` ("end=").
* The patched encoder is built in memory from
  ``models-native/parakeet06b-v2/encoder.int8.onnx`` (override with
  ``--model-dir`` or ``FROST_STATEFUL_MODEL_DIR``).  Nothing is written to disk
  unless ``--cache-dir`` is given explicitly (~650 MB file).
* The summary/JSON include per-chunk token counts (``chunk_n_tokens``),
  detector signals (``raw_mel_max``, ``speech_active``, ``tokens_cumulative``)
  and chunk/KV geometry, handy for spotting rare blank-run collapses.
* Optional display-only provisional stream (``--provisional``, default off;
  ``--provisional-config M8|U8``): a second A=8 stream on the same ORT encoder
  session prints dim tail lines ``[prov t=...]`` with its own token grid (never
  commits; committed tokens/final text unchanged).  ``--provisional`` switches
  the default session graph_opts to ``linpos_cache+linpos_pt+dw_exact+pre_nomask``
  (mask-capable; M8 hides lookahead keys and cannot use the ``nomask`` graph, while
  ``linpos_pt`` / ``pre_nomask`` are bit-exact transforms independent of the
  attention mask).  Provisional finish is never run and a provisional collapse
  alert clears/aborts dim only.
* Final pass (``--final-pass off|auto|always``, default ``off`` for backward
  compatibility; the live server/page default is ``auto``): whole-file single-shot
  refinement at finish using the buffered utterance audio (same code path as the
  collapse fallback).  ``off`` = no extra refinement (collapse fallback safety is
  always active); ``auto`` = refine when collapse-flagged OR utterance duration
  >= 6.0 s; ``always`` = refine every utterance.  Collapse-flagged utterances are
  refined once by the fallback and never refined again.  Refined results report
  ``text_source="final_pass_whole"`` (or ``"fallback_whole"``), keep the streaming
  text in ``stream_text`` / ``provisional_text``, rebuild the structural view and
  exports from the timed refined tokens, and record ``final_pass`` gate/provenance
  info in the summary JSON.
* Optional structural view (``--structure`` / ``--markdown``, default off):
  derives blocks/markdown from committed tokens (``frost/view/structure.py``)
  and prints the markdown + validation summary; ``--export-format``
  ``txt|md|srt|vtt|json|all`` prints or writes (``--export-out``) the exports.
  Raw text/tokens are unchanged.
* Collapse detector + fallback: in audio mode the session flags rare long-clip
  blank runs (2 consecutive speech-active zero-token chunks after >= 3 tokens,
  or the finish trailing-rate belt) and, once in ``finish()``, replaces the
  provisional streaming text with a whole-file single-shot fallback (see
  ``docs/STATEFUL_HARDEN_REPORT.md``).  Tokens printed live stay the
  provisional streaming commits; a ``[collapse]`` / ``[fallback]`` notice is
  printed and the summary/JSON report ``text_source``, ``replaced_provisional``,
  ``provisional_text``, ``collapse_alert`` and ``fallback_elapsed_s``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream.stateful_encoder import (  # noqa: E402
    DEFAULT_CONFIG, DEFAULT_FINAL_PASS, DEFAULT_GRAPH_OPTS, DEFAULT_NORMALIZER, DEFAULT_PROVISIONAL_CONFIG,
    FINAL_PASS_AUTO_MIN_DUR_S, FINAL_PASS_MODES, N_MELS, PROVISIONAL_CONFIGS, SAMPLE_RATE, STREAM_CONFIGS,
    StatefulParakeetSession, get_stream_config, normalize_final_pass,
)
from frost.view.structure import validate_structure  # noqa: E402


def read_wav_16k(path: str | Path) -> np.ndarray:
    """Read a 16 kHz WAV as mono float32 (first channel if multichannel)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"wav not found: {p}")
    try:
        import soundfile as sf

        x, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001 - stdlib fallback (16-bit PCM WAV)
        with wave.open(str(p), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError(f"unsupported sample width {w.getsampwidth() * 8} bit (need 16-bit PCM or soundfile)")
            sr = w.getframerate()
            ch = w.getnchannels()
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            x = raw.reshape(-1, ch) if ch > 1 else raw
    if int(sr) != SAMPLE_RATE:
        raise ValueError(f"{p}: sample rate {sr} Hz, expected 16000 Hz mono")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x[:, 0]
    return np.ascontiguousarray(x.ravel())


def _ms_stats(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    a = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 1),
        "p50": round(float(np.median(a)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": round(float(a.max()), 1),
    }


def _s_stats(values_s: list[float]) -> dict:
    if not values_s:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    a = np.asarray(values_s, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.median(a)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(a.max()), 3),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Realtime-paced streaming simulator for the state-cached Parakeet-TDT encoder.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("wav", help="16 kHz mono WAV file")
    ap.add_argument("--config", default=DEFAULT_CONFIG, choices=sorted(STREAM_CONFIGS),
                    help="streaming config: U24 (fixed default: Q16 A24 L128 W128) or U16 "
                         "(legacy/experimental/unreliable: A=16 collapses on long clips)")
    ap.add_argument("--no-realtime", action="store_true", help="feed as fast as possible (no sleeping)")
    ap.add_argument("--pace-ms", type=float, default=10.0,
                    help="audio quantum in realtime mode (milliseconds; 10 ms = one mel frame)")
    ap.add_argument("--norm", default=DEFAULT_NORMALIZER, choices=["running", "utterance"],
                    help="normalization: running=causal Welford (live default), utterance=per-utterance parity mode")
    ap.add_argument("--threads", type=int, default=2, help="ORT intra-op threads")
    ap.add_argument("--model-dir", default=None, help="model dir (default: models-native/parakeet06b-v2 or env)")
    ap.add_argument("--cache-dir", default=None,
                    help="optional dir to cache patched encoder ONNX bytes (~650 MB; default: memory only)")
    ap.add_argument("--json", default=None, help="optional path to write summary JSON")
    ap.add_argument("--verbose", action="store_true", help="also print a line per chunk (even when it emits no token)")
    ap.add_argument("--verbose-build", action="store_true", help="print graph build progress")
    ap.add_argument("--provisional", dest="provisional", action="store_true", default=False,
                    help="enable the display-only provisional stream (dim tail; default off)")
    ap.add_argument("--no-provisional", dest="provisional", action="store_false",
                    help="disable the provisional stream (default)")
    ap.add_argument("--provisional-config", default=DEFAULT_PROVISIONAL_CONFIG, choices=sorted(PROVISIONAL_CONFIGS),
                    help="display-only provisional preset (M8 default/stable; U8 opt-in)")
    ap.add_argument("--structure", "--markdown", dest="structure", action="store_true", default=False,
                    help="derive the structural view (blocks/markdown) from committed tokens")
    ap.add_argument("--export-format", default=None, choices=["txt", "md", "markdown", "srt", "vtt", "json", "all"],
                    help="print or write an export of the final structural view (implies --structure)")
    ap.add_argument("--export-out", default=None,
                    help="optional output file for --export-format (or directory for 'all'); default prints to stdout")
    ap.add_argument("--graph-opts", default=None,
                    help="graph_opts for the encoder session (default: linpos_cache+linpos_pt+dw_exact+nomask+"
                         "pre_nomask, or linpos_cache+linpos_pt+dw_exact+pre_nomask when --provisional is enabled "
                         "because M8 needs attention masks)")
    ap.add_argument("--final-pass", default=DEFAULT_FINAL_PASS, choices=list(FINAL_PASS_MODES),
                    help="whole-file single-shot refinement at finish: off (default, streaming only; collapse "
                         "fallback safety still active), auto (refine when collapse-flagged or audio >= "
                         f"{FINAL_PASS_AUTO_MIN_DUR_S:g}s), always (refine every utterance)")
    args = ap.parse_args(argv)
    final_pass_mode = normalize_final_pass(args.final_pass)
    if args.export_format is not None:
        args.structure = True
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    cfg = get_stream_config(args.config)
    if cfg.experimental:
        print(f"WARNING: config {cfg.name} is experimental/unreliable: {cfg.notes}", file=sys.stderr, flush=True)
    try:
        x = read_wav_16k(args.wav)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 2
    audio_s = len(x) / float(SAMPLE_RATE)

    if args.graph_opts is not None:
        graph_opts = args.graph_opts
    elif args.provisional:
        graph_opts = "linpos_cache+linpos_pt+dw_exact+pre_nomask"   # mask-capable: M8 hides lookahead keys; U8 works too
    else:
        graph_opts = DEFAULT_GRAPH_OPTS

    t_load = time.perf_counter()
    try:
        session = StatefulParakeetSession.from_pretrained(
            config=cfg, normalizer=args.norm, threads=args.threads, model_dir=args.model_dir,
            cache_dir=args.cache_dir, verbose=args.verbose_build, graph_opts=graph_opts,
            provisional_enabled=bool(args.provisional),
            provisional_config=(args.provisional_config if args.provisional else None),
            structure_enabled=bool(args.structure), final_pass=final_pass_mode)
    except Exception as e:  # noqa: BLE001
        print(f"error: failed to build/load stateful encoder: {e}", file=sys.stderr)
        return 3
    load_s = time.perf_counter() - t_load
    print(f"[load] patched encoder + TDT ready in {load_s:.1f}s", file=sys.stderr, flush=True)
    mode = "fast" if args.no_realtime else "realtime"
    L_eff = session.encoder.left_cache
    W_eff = session.encoder.cache_window
    print(f"config={cfg.name} Q={cfg.core_q} A={cfg.lookahead} L={L_eff} W={W_eff} norm={args.norm} "
          f"mode={mode} audio={audio_s:.2f}s samples={len(x)} threads={args.threads} wav={Path(args.wav).name} "
          f"graph_opts={'+'.join(session.encoder.graph_opts) or 'reference'} iobinding={session.encoder.iobinding_stats['active']}",
          flush=True)
    print(f"final_pass={final_pass_mode} (auto min duration {FINAL_PASS_AUTO_MIN_DUR_S:g}s)", flush=True)
    if args.provisional:
        pcfg = session.provisional_config
        pactive = "active" if session.provisional_active or session.normalizer.causal else "inactive (non-causal normalizer)"
        print(f"provisional=on config={pcfg.name if pcfg is not None else '?'} Q={pcfg.core_q if pcfg else '?'} "
              f"A={pcfg.lookahead if pcfg else '?'} hide_lookahead_keys="
              f"{getattr(session._provisional_encoder, 'hide_lookahead_keys', '?')} ({pactive})", flush=True)
    if args.structure:
        print("structure=on (derived view over committed tokens; raw text/tokens unchanged)", flush=True)

    chunks: list = []
    tokens: list = []
    prov_chunks: list = []
    prov_tokens: list = []
    alert_shown = False
    prov_alert_shown = False
    session.reset()

    def handle(res) -> None:
        nonlocal alert_shown, prov_alert_shown
        if res.collapse_alert is not None and not alert_shown:
            alert_shown = True
            a = res.collapse_alert
            print(f"[collapse] alert: chunk={a['chunk']} audio_end={a['audio_end_s']:.2f}s reason={a['reason']} "
                  f"tokens_cumulative={a['tokens_cumulative']} speech_sec={a['speech_sec']:.2f}", flush=True)
        for ev in getattr(res, "rescue_events", None) or []:
            print(f"[rescue] {ev['source']}: chunk={ev['alert_chunk']} first_zero={ev['first_zero']} "
                  f"rewind_to={ev['rewind_to']} quarantine={ev['quarantine_mode']} rest "
                  f"(wave-14 local replay; tokens from rewind_to onward are re-committed, no whole-file fallback)",
                  flush=True)
        for ch in res.chunks:
            chunks.append(ch)
            tokens.extend(ch.tokens)
            if ch.tokens:
                for ev in ch.tokens:
                    print(f"[t={ch.audio_ready_s:7.2f}s] {ev.piece!r}  frame={ev.frame} end={ev.t_s:6.2f}s "
                          f"lag={max(0.0, ev.lag_s):5.2f}s chunk={ch.chunk} enc={ch.enc_s * 1000:5.0f}ms",
                          flush=True)
            if args.verbose:
                rm = "n/a" if ch.raw_mel_max is None else f"{ch.raw_mel_max:.2f}"
                print(f"[t={ch.audio_ready_s:7.2f}s] (chunk {ch.chunk}: core={ch.core} T_new={ch.T_new} "
                      f"emitted={ch.emitted_before}->{ch.emitted_after} kv_past={ch.cache_len_before}->"
                      f"{ch.cache_len_after} T_total={ch.T_total} window_mel={ch.window_mel} raw_mel_max={rm} "
                      f"speech={ch.speech_active} enc={ch.enc_s * 1000:.0f}ms dec={ch.dec_s * 1000:.0f}ms "
                      f"tokens={len(ch.tokens)})", flush=True)
        if res.provisional_chunks:
            for ch in res.provisional_chunks:
                prov_chunks.append(ch)
                prov_tokens.extend(ch.tokens)
                is_alert = (res.provisional_alert is not None
                            and ch.chunk == int(res.provisional_alert.get("chunk", -1)))
                status = " [PROVISIONAL ALERT: dim cleared]" if is_alert else ""
                ptext = "".join(t.piece for t in ch.tokens).replace("\u2581", " ").strip()
                print(f"[prov t={ch.audio_ready_s:7.2f}s] chunk={ch.chunk} frames=[{ch.emitted_before},{ch.emitted_after}) "
                      f"n={len(ch.tokens)} enc={ch.enc_s * 1000:4.0f}ms dec={ch.dec_s * 1000:3.0f}ms "
                      f"dim={ptext!r}{status}", flush=True)
                if args.verbose:
                    for ev in ch.tokens:
                        print(f"[prov-tok t={ch.audio_ready_s:7.2f}s] {ev.piece!r}  frame={ev.frame} "
                              f"lag={max(0.0, ev.lag_s):5.2f}s chunk={ch.chunk}", flush=True)
        if res.provisional_alert is not None and not prov_alert_shown:
            prov_alert_shown = True
            a = res.provisional_alert
            print(f"[prov-collapse] alert: chunk={a['chunk']} audio_end={a['audio_end_s']:.2f}s reason={a['reason']} "
                  f"tokens_cumulative={a['tokens_cumulative']} speech_sec={a['speech_sec']:.2f} "
                  f"-> provisional stream aborted for this utterance (committed unaffected)", flush=True)

    t_feed = time.perf_counter()
    if args.no_realtime:
        handle(session.feed_audio(x))
        fin_res = session.finish()
        handle(fin_res)
        wall_s = time.perf_counter() - t_feed
    else:
        step = max(1, int(round(SAMPLE_RATE * args.pace_ms / 1000.0)))
        t0 = time.perf_counter()
        for pos in range(0, len(x), step):
            target = t0 + pos / float(SAMPLE_RATE)
            dt = target - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            handle(session.feed_audio(x[pos:pos + step]))
        # hold the audio clock to the end of the file before flushing the tail
        dt = t0 + audio_s - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
        fin_res = session.finish()
        handle(fin_res)
        wall_s = time.perf_counter() - t0
    if fin_res.collapse_cancelled:
        print(f"[collapse] provisional alert cancelled at finish (normal blank tail; no fallback)",
              flush=True)
    elif fin_res.collapse_alert is not None:
        a = fin_res.collapse_alert
        print(f"[collapse] alert confirmed: chunk={a['chunk']} audio_end={a['audio_end_s']:.2f}s reason={a['reason']} "
              f"tokens_cumulative={a['tokens_cumulative']} speech_sec={a['speech_sec']:.2f}", flush=True)
    if fin_res.text_source == "fallback_whole":
        print(f"[fallback] whole-file single-shot fallback replaced the provisional streaming text "
              f"(elapsed {fin_res.fallback_elapsed_s:.2f}s)", flush=True)
        print(f"[fallback] provisional: {fin_res.provisional_text}", flush=True)
        print(f"[fallback] final: {fin_res.text}", flush=True)
    elif fin_res.text_source == "final_pass_whole":
        fpinfo = session.final_pass_stats or {}
        print(f"[final_pass] whole-file single-shot refinement (mode={fpinfo.get('mode')} reason={fpinfo.get('reason')} "
              f"elapsed={fin_res.fallback_elapsed_s:.2f}s changed={fpinfo.get('changed')})", flush=True)
        if fin_res.replaced_provisional:
            print(f"[final_pass] streaming: {fin_res.provisional_text}", flush=True)
            print(f"[final_pass] final: {fin_res.text}", flush=True)
        else:
            print(f"[final_pass] refined text identical to streaming text: {fin_res.text}", flush=True)

    # ---- summary -----------------------------------------------------------
    if getattr(session, "rescued", False):
        # a local rewind replaced part of the committed stream; summarize the final timeline only
        chunks[:] = list(session.chunks)
        tokens[:] = list(session.tokens)
    enc_s = float(sum(ch.enc_s for ch in chunks))
    dec_s = float(sum(ch.dec_s for ch in chunks))
    enc_ms = _ms_stats([ch.enc_s * 1000.0 for ch in chunks])
    tot_ms = _ms_stats([(ch.enc_s + ch.dec_s) * 1000.0 for ch in chunks])
    lags = [max(0.0, ev.lag_s) for ev in tokens]
    lag_stats = _s_stats(lags)
    text = session.text
    frames = int(session.encoder.cache_len)
    mel_frames = int(session.encoder.n_mel)
    chunk_token_counts = [len(ch.tokens) for ch in chunks]
    summary = {
        "wav": str(args.wav),
        "config": cfg.name, "core_q": cfg.core_q, "lookahead": cfg.lookahead,
        "left_cache": L_eff, "cache_window": W_eff, "experimental": bool(cfg.experimental),
        "normalizer": args.norm, "mode": mode, "threads": int(args.threads),
        "audio_s": round(audio_s, 4), "samples": int(len(x)),
        "load_s": round(load_s, 2), "feed_wall_s": round(wall_s, 3),
        "mel_frames": mel_frames, "frames": frames, "frames_expected": (mel_frames + 7) // 8,
        "n_chunks": len(chunks), "n_tokens": len(tokens), "n_joins": int(session.tdt.joins),
        "enc_s": round(enc_s, 4), "dec_s": round(dec_s, 4),
        "enc_rtf": round(enc_s / audio_s, 4) if audio_s > 0 else None,
        "dec_rtf": round(dec_s / audio_s, 4) if audio_s > 0 else None,
        "e2e_rtf": round((enc_s + dec_s) / audio_s, 4) if audio_s > 0 else None,
        "wall_rtf": round(wall_s / audio_s, 4) if audio_s > 0 else None,
        "chunk_ms_enc": enc_ms, "chunk_ms_total": tot_ms, "token_lag_s": lag_stats,
        "chunk_n_tokens": chunk_token_counts,
        "chunk_zero_token": [i for i, n in enumerate(chunk_token_counts) if n == 0],
        "collapse_flagged": bool(session.collapse_flagged), "collapse_alert": session.collapse_alert,
        "collapse_confirmed": bool(session.collapse_confirmed),
        "collapse_cancelled": bool(session._collapse_cancelled_alert is not None),
        "collapse_cancelled_alert": session.collapse_cancelled_alert,
        "text_source": session.text_source, "replaced_provisional": bool(session.replaced_provisional),
        "stream_text": session.stream_text, "stream_raw": session.stream_raw,
        "provisional_text": (session.provisional_text if session.text_source != "streaming" else None),
        "fallback_elapsed_s": (round(session.fallback_elapsed_s, 3) if session.fallback_elapsed_s is not None else None),
        "fallback_stats": session.fallback_stats,
        "fallback_runs": 1 if session.fallback_stats is not None else 0,
        "final_pass": session.final_pass_stats,
        "final_pass_mode": final_pass_mode,
        "final_pass_applied": bool(session.final_pass_applied),
        "final_pass_runs": 1 if session.final_pass_applied else 0,
        "iobinding": session.encoder.iobinding_stats,
        "text": text, "raw": session.raw,
        "tokens": [
            {"index": ev.index, "frame": ev.frame, "token": ev.token, "piece": ev.piece, "t_s": round(ev.t_s, 3),
             "chunk_audio_ready_s": round(ev.chunk_audio_ready_s, 3), "lag_s": round(max(0.0, ev.lag_s), 3),
             "chunk": ev.chunk, "streaming_only": bool(session.text_source != "streaming")} for ev in tokens],
        "chunks": [
            {"chunk": ch.chunk, "T_new": ch.T_new, "core": ch.core, "sub_start": ch.sub_start,
             "emitted_before": ch.emitted_before, "emitted_after": ch.emitted_after, "pos_core": ch.pos_core,
             "cache_len_before": ch.cache_len_before, "cache_len_after": ch.cache_len_after,
             "T_total": ch.T_total, "window_start_mel": ch.window_start_mel, "window_end_mel": ch.window_end_mel,
             "window_mel": ch.window_mel, "audio_ready_s": round(ch.audio_ready_s, 3),
             "core_start_s": round(ch.core_start_s, 3), "core_end_s": round(ch.core_end_s, 3),
             "masked_frac": round(ch.masked_frac, 5), "enc_ms": round(ch.enc_s * 1000.0, 1),
             "dec_ms": round(ch.dec_s * 1000.0, 1), "n_tokens": len(ch.tokens),
             "zero_token": len(ch.tokens) == 0, "tokens_cumulative": ch.tokens_cumulative,
             "raw_mel_max": (round(ch.raw_mel_max, 3) if ch.raw_mel_max is not None else None),
             "speech_active": bool(ch.speech_active), "joiner": ch.joiner} for ch in chunks],
    }
    if args.provisional:
        pstats = session.provisional_stats or {}
        summary["provisional"] = {
            "config": (session.provisional_config.name if session.provisional_config is not None else args.provisional_config),
            "stats": pstats,
            "stream_text": session.provisional_stream_text,
            "raw": (session._provisional_tdt.raw if session._provisional_tdt is not None else ""),
            "flagged": bool(session.provisional_collapse_flagged),
            "alert": session.provisional_collapse_alert,
            "aborted": bool(session.provisional_aborted),
            "abort_reason": session.provisional_abort_reason,
            "tokens": [
                {"index": ev.index, "frame": ev.frame, "token": ev.token, "piece": ev.piece,
                 "t_s": round(ev.t_s, 3), "lag_s": round(max(0.0, ev.lag_s), 3), "chunk": ev.chunk}
                for ev in prov_tokens],
            "chunks": [
                {"chunk": ch.chunk, "frames": [ch.emitted_before, ch.emitted_after], "core": ch.core,
                 "T_new": ch.T_new, "pos_core": ch.pos_core, "masked_frac": round(ch.masked_frac, 5),
                 "audio_ready_s": round(ch.audio_ready_s, 3), "enc_ms": round(ch.enc_s * 1000.0, 1),
                 "dec_ms": round(ch.dec_s * 1000.0, 1), "n_tokens": len(ch.tokens),
                 "zero_token": len(ch.tokens) == 0, "tokens_cumulative": ch.tokens_cumulative,
                 "raw_mel_max": (round(ch.raw_mel_max, 3) if ch.raw_mel_max is not None else None),
                 "speech_active": bool(ch.speech_active), "joiner": ch.joiner} for ch in prov_chunks],
        }
    structure_info = None
    if args.structure:
        exports = session.structure_exports() or {"txt": "", "md": "", "srt": "", "vtt": "", "json": []}
        blocks = session.structure_blocks
        raw_text = session.raw.replace("\u2581", " ").strip()
        structure_info = {
            "blocks": blocks,
            "markdown": session.structure_markdown,
            "tail_raw": session.structure_tail_raw,
            "version": session.structure_version,
            "raw_word_count": len(raw_text.split()),
            "validation": validate_structure(raw_text, blocks),
            "exports": {k: exports[k] for k in ("txt", "md", "srt", "vtt")},
        }
        summary["structure"] = structure_info

    print("-" * 72)
    print(f"text: {text}")
    print(f"text_source={summary['text_source']} replaced_provisional={summary['replaced_provisional']} "
          f"collapse_flagged={summary['collapse_flagged']} fallback_elapsed_s={summary['fallback_elapsed_s']} "
          f"final_pass={final_pass_mode} final_pass_applied={summary['final_pass_applied']} "
          f"final_pass_reason={(summary['final_pass'] or {}).get('reason')}")
    if summary["text_source"] != "streaming":
        print(f"streaming_text: {session.stream_text}")
    if summary["collapse_alert"] is not None:
        print(f"collapse_alert: {summary['collapse_alert']}")
    if summary["collapse_cancelled_alert"] is not None:
        print(f"collapse_cancelled_alert: {summary['collapse_cancelled_alert']}")
    print(f"tokens={len(tokens)} joins={summary['n_joins']} frames={frames}/{summary['frames_expected']} "
          f"mel_frames={mel_frames} chunks={len(chunks)}")
    print(f"chunk_tokens: {chunk_token_counts}")
    print(f"audio={audio_s:.2f}s load={load_s:.1f}s feed_wall={wall_s:.2f}s wall_rtf={summary['wall_rtf']} "
          f"enc_rtf={summary['enc_rtf']} dec_rtf={summary['dec_rtf']} e2e_rtf={summary['e2e_rtf']}")
    print(f"chunk_ms[enc]   mean={enc_ms['mean']} p50={enc_ms['p50']} p95={enc_ms['p95']} max={enc_ms['max']}")
    print(f"chunk_ms[total] mean={tot_ms['mean']} p50={tot_ms['p50']} p95={tot_ms['p95']} max={tot_ms['max']}")
    print(f"token_lag_s     mean={lag_stats['mean']} p50={lag_stats['p50']} p95={lag_stats['p95']} "
          f"max={lag_stats['max']} (n={lag_stats['n']})")
    if args.provisional:
        pi = summary["provisional"]
        ps = pi["stats"]
        print(f"provisional config={pi['config']} feed_chunks={ps.get('feed_chunks', 0)} "
              f"feed_tokens={ps.get('feed_tokens', 0)} flagged={pi['flagged']} aborted={pi['aborted']} "
              f"enc_s={ps.get('enc_s', 0.0)} enc_rtf={ps.get('enc_rtf')} "
              f"chunk_ms mean={ps.get('chunk_ms_mean')} p95={ps.get('chunk_ms_p95')}")
        print(f"provisional_text: {pi['stream_text']}")
        if pi["flagged"]:
            print(f"provisional_alert: {pi['alert']}")
    if args.structure and structure_info is not None:
        print("-" * 72)
        print("structured_markdown:")
        print(structure_info["markdown"])
        print("-" * 72)
        print(f"structure_blocks={[(b['type'], len(b['items'])) for b in structure_info['blocks']]} "
              f"tail_raw={structure_info['tail_raw']!r} version={structure_info['version']} "
              f"validation_ok={structure_info['validation']['ok']} "
              f"raw_words={structure_info['validation']['raw_word_count']} "
              f"content_words={structure_info['validation']['view_content_word_count']} "
              f"consumed_cues={structure_info['validation']['consumed_cue_word_count']}")
        if args.export_format:
            fmt = args.export_format
            fmt_map = {"txt": "txt", "md": "md", "markdown": "md", "srt": "srt", "vtt": "vtt", "json": "json"}
            fmts = ["txt", "md", "srt", "vtt", "json"] if fmt == "all" else [fmt_map[fmt]]
            exports = session.structure_exports() or {}
            for f in fmts:
                if f == "json":
                    body = json.dumps(structure_info["blocks"], indent=1, ensure_ascii=False)
                else:
                    body = exports.get(f, "")
                if args.export_out:
                    outp = Path(args.export_out)
                    if len(fmts) == 1:
                        outp.parent.mkdir(parents=True, exist_ok=True)
                        out_file = outp
                    else:
                        outp.mkdir(parents=True, exist_ok=True)
                        out_file = outp / f"transcript.{f}"
                    out_file.write_text(body, encoding="utf-8")
                    print(f"export[{f}]: {out_file}", flush=True)
                else:
                    print(f"----- export:{f} -----")
                    print(body)
    if args.json:
        outp = Path(args.json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"json: {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
