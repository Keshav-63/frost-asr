#!/usr/bin/env python3
"""Full LibriSpeech test-clean + test-other streaming benchmark for Frost U24.

Runs the current default Frost stateful streaming engine on every utterance of
the official LibriSpeech test-clean (2,620) and test-other (2,939) parquet
splits as *chunked streaming* (StatefulParakeetSession with causal running
normalisation, incremental TDT, default U24 graph opts, no final pass;
collapse fallback stays active as in the live default).

Outputs:
  * resumable per-utterance JSONL checkpoints under --ckpt-dir
  * summary JSON under --out-json with pooled/macro WER + CER under both
    Whisper EnglishTextNormalizer (open_asr_leaderboard) and frost.wer
    normalisers, for the effective output (`text`) and the pure streaming
    pass (`stream_text`), plus RTF / chunk timing / fallback statistics.

Usage:
  python experiments/full_libri_bench.py --limit 4 --ckpt-dir .../test_ckpt --out-json .../test.json
  python experiments/full_libri_bench.py --threads 2
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_NORM_ROOT = ROOT / "experiments" / "whisper_normalizer"
if _NORM_ROOT.exists() and str(_NORM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NORM_ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402

from frost.stream.stateful_encoder import StatefulParakeetSession, get_stream_config, normalize_halo_mode  # noqa: E402
from frost.wer import _edit_distance, corpus_cer, corpus_wer  # noqa: E402


def get_whisper_normalizer():
    from normalizer.normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer()


def libri_dir() -> Path:
    for cand in (
        Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "opencode" / "librispeech",
        Path(os.environ.get("TEMP", "")) / "opencode" / "librispeech",
    ):
        if (cand / "test.clean.parquet").exists():
            return cand
    raise FileNotFoundError("librispeech parquet dir not found (expected Temp/opencode/librispeech)")


SPLITS = [
    ("test-clean", "test.clean.parquet", 2620),
    ("test-other", "test.other.parquet", 2939),
]


def _run_signature(cfg, cfg_name: str, halo_mode: str, encoder, final_pass: str = "off",
                   rescue: str = "off") -> dict:
    """Identity of a benchmark run; stored in the checkpoint dir to prevent mixing configs/halo modes."""
    return {
        "config": str(cfg_name), "config_resolved": str(cfg.name), "conv_halo": str(halo_mode),
        "lookahead": int(encoder.lookahead), "core_q": int(encoder.core_q),
        "left_cache": encoder.left_cache, "cache_window": encoder.cache_window,
        "graph_opts": list(encoder.graph_opts), "normalizer": "running", "final_pass": str(final_pass),
        "rescue": str(rescue), "provisional": False, "structure": False,
    }


def _check_ckpt_signature(ckpt_dir: Path, sig: dict) -> None:
    """Refuse to mix stale rows from another config/halo mode (or unsigned legacy checkpoints)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sig_path = ckpt_dir / "run_signature.json"
    if sig_path.exists():
        old = json.loads(sig_path.read_text(encoding="utf-8"))
        if old != sig:
            raise RuntimeError(
                f"checkpoint dir {ckpt_dir} belongs to a different run: {old} != {sig}. "
                "Use a fresh --ckpt-dir (and --out-json) for each config/halo mode.")
        return
    existing = sorted(q.name for q in ckpt_dir.glob("*.jsonl") if q.stat().st_size > 0)
    if existing:
        raise RuntimeError(
            f"checkpoint dir {ckpt_dir} has existing rows {existing} but no run_signature.json; "
            "refusing to mix an unsigned/older checkpoint with this config. Use a fresh --ckpt-dir.")
    sig_path.write_text(json.dumps(sig, indent=1), encoding="utf-8")


def _load_ckpt(path: Path) -> dict[int, dict]:
    recs: dict[int, dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001 - tolerate truncated tail line
                    continue
                recs[int(r["idx"])] = r
    return recs


def _iter_parquet(parquet_path: Path, want_cols):
    pf = pq.ParquetFile(parquet_path)
    cols = ["audio", "text"]
    if "id" in want_cols:
        cols.append("id")
    g = 0
    for batch in pf.iter_batches(batch_size=16, columns=cols):
        audios = batch.column("audio").to_pylist()
        texts = batch.column("text").to_pylist()
        ids = batch.column("id").to_pylist() if "id" in cols else [None] * len(texts)
        for j in range(len(texts)):
            yield g + j, ids[j], audios[j], texts[j]
        g += len(texts)


def _decode_audio(raw_audio) -> np.ndarray:
    raw = raw_audio["bytes"] if isinstance(raw_audio, dict) else raw_audio
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    if int(sr) != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sr}")
    return np.ascontiguousarray(x, dtype=np.float32)


def _metrics(rows: list[dict], text_field: str, whisper_norm, frost_norm_cache=None) -> dict:
    """Pooled and macro WER/CER under Whisper and frost.wer normalisers."""
    n = len(rows)
    out: dict = {"n_utts": n}
    # ---- Whisper EnglishTextNormalizer ----
    tot_wer_edits = tot_words = 0
    tot_cer_edits = tot_chars = 0
    per_utt_wer = []
    empty_hyp = 0
    empty_ref = 0
    for r in rows:
        ref = whisper_norm(r["ref"])
        hyp = whisper_norm(r.get(text_field) or "")
        rt, ht = ref.split(), hyp.split()
        if not rt:
            empty_ref += 1
            e = 0 if not ht else len(ht)
            w = 0
        else:
            e = _edit_distance(rt, ht)
            w = len(rt)
            per_utt_wer.append(e / w)
        tot_wer_edits += e
        tot_words += w
        if not hyp:
            empty_hyp += 1
        rc, hc = list(ref), list(hyp)
        ce = _edit_distance(rc, hc)
        tot_cer_edits += ce
        tot_chars += len(rc)
    out["whisper_wer"] = {
        "pooled_wer": (tot_wer_edits / tot_words) if tot_words else None,
        "pooled_cer": (tot_cer_edits / tot_chars) if tot_chars else None,
        "edits": tot_wer_edits,
        "ref_words": tot_words,
        "cer_edits": tot_cer_edits,
        "ref_chars": tot_chars,
        "macro_utt_wer": float(np.mean(per_utt_wer)) if per_utt_wer else None,
        "n_scored_utt": len(per_utt_wer),
        "empty_hyp": empty_hyp,
        "empty_ref": empty_ref,
    }
    # ---- frost.wer normaliser ----
    refs = [r["ref"] for r in rows]
    hyps = [r.get(text_field) or "" for r in rows]
    out["frost"] = {
        "corpus_wer": corpus_wer(refs, hyps),
        "corpus_cer": corpus_cer(refs, hyps),
    }
    return out


def _timing_metrics(rows: list[dict]) -> dict:
    audio = sum(float(r["dur_s"]) for r in rows)
    wall = sum(float(r["wall_s"]) for r in rows)
    enc = sum(float(r["enc_s"]) for r in rows)
    dec = sum(float(r["dec_s"]) for r in rows)
    chunks = sum(int(r["n_chunks"]) for r in rows)
    all_ms = [float(v) for r in rows for v in r.get("chunk_ms", [])]
    arr = np.asarray(all_ms, dtype=np.float64) if all_ms else np.zeros(0)
    sources: dict[str, int] = {}
    for r in rows:
        s = str(r.get("text_source", "streaming"))
        sources[s] = sources.get(s, 0) + 1
    final_pass_elapsed = float(sum(float(r.get("fallback_elapsed_s") or 0.0) for r in rows
                                   if str(r.get("text_source", "")) == "final_pass_whole"))
    # streaming-only wall time: subtract stop-time smart/auto/always whole-file refinement passes
    # (collapse fallback time stays inside wall_s, matching the baseline convention where fallback ran).
    wall_streaming = max(0.0, wall - final_pass_elapsed)
    return {
        "n_utts": len(rows),
        "audio_s": audio,
        "wall_s": wall,
        "rtf": (wall / audio) if audio else None,
        "rtfx": (audio / wall) if wall else None,
        "rtf_streaming_only": (wall_streaming / audio) if audio else None,
        "rtfx_streaming_only": (audio / wall_streaming) if wall_streaming > 0 else None,
        "final_pass_utts": int(sources.get("final_pass_whole", 0)),
        "final_pass_elapsed_s": final_pass_elapsed,
        "final_pass_wall_frac": (final_pass_elapsed / wall) if wall else None,
        "enc_s": enc,
        "dec_s": dec,
        "enc_rtf": (enc / audio) if audio else None,
        "dec_rtf": (dec / audio) if audio else None,
        "n_chunks": chunks,
        "chunk_ms_mean": float(arr.mean()) if arr.size else None,
        "chunk_ms_p50": float(np.percentile(arr, 50)) if arr.size else None,
        "chunk_ms_p95": float(np.percentile(arr, 95)) if arr.size else None,
        "chunk_ms_max": float(arr.max()) if arr.size else None,
        "text_source_counts": sources,
        "fallback_utts": int(sources.get("fallback_whole", 0)),
        "fallback_elapsed_s": float(sum(float(r.get("fallback_elapsed_s") or 0.0) for r in rows)),
        "rescued_utts": int(sum(1 for r in rows if r.get("rescued") or int(r.get("rescue_count") or 0) > 0)),
        "rescue_events": int(sum(int(r.get("rescue_count") or 0) for r in rows)),
        "rescue2_utts": int(sum(1 for r in rows if int(r.get("rescue_count") or 0) >= 2)),
        "collapse_alert_utts": int(sum(1 for r in rows if r.get("collapse_alert"))),
        "collapse_cancelled_utts": int(sum(1 for r in rows if r.get("collapse_cancelled"))),
        "n_tokens": int(sum(int(r.get("n_tokens", 0)) for r in rows)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libri-dir", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="limit utterances per split (smoke test only)")
    ap.add_argument("--splits", default="test-clean,test-other")
    ap.add_argument("--config", default="U24",
                    help="stream config preset (U24, U24H14, U20H, U22H, U24H, U20M, U24M, ...)")
    ap.add_argument("--conv-halo", default=None,
                    help="override conv halo mode: none | mean | mean_tailgate (default: from config)")
    ap.add_argument("--final-pass", default="off", choices=["off", "auto", "always", "smart", "digit"],
                    help="whole-file refinement mode at finish (default off = pure streaming + collapse fallback)")
    ap.add_argument("--rescue", default="auto", choices=["auto", "off", "rewind"],
                    help="wave-14 online collapse rescue mode (default auto = rewind when the encoder graph has "
                         "conv_halo; local rewind+halo replay, no whole-file fallback unless rescue fails)")
    ap.add_argument("--feature-dump", default=None, metavar="PATH",
                    help="optional per-chunk feature dump JSONL sidecar (default None = off, zero behavior change). "
                         "Meta/done sidecars are written next to PATH; use a wave15/ path, e.g. "
                         "%%LOCALAPPDATA%%/Temp/opencode/wave15/task04_full_libri_features.jsonl")
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args(argv)

    libri = Path(args.libri_dir) if args.libri_dir else libri_dir()
    tmp_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else tmp_root / "full_libri_bench_run"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json) if args.out_json else ROOT / "results" / "libri_full_bench.json"
    want_splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    whisper_norm = get_whisper_normalizer()

    print(f"[bench] libri_dir={libri} ckpt_dir={ckpt_dir} out_json={out_json} threads={args.threads} splits={want_splits} "
          f"config={args.config} conv_halo={args.conv_halo or 'cfg'} final_pass={args.final_pass} rescue={args.rescue}", flush=True)
    t_load0 = time.perf_counter()
    sess = StatefulParakeetSession.from_pretrained(
        config=args.config, normalizer="running", threads=args.threads, final_pass=args.final_pass,
        provisional_enabled=False, structure_enabled=False, conv_halo=args.conv_halo, rescue=args.rescue,
    )
    cfg = get_stream_config(args.config)
    halo_mode = normalize_halo_mode(sess.encoder.conv_halo)
    sig = _run_signature(cfg, args.config, halo_mode, sess.encoder, args.final_pass, sess.rescue_mode)
    _check_ckpt_signature(ckpt_dir, sig)
    dumper = None
    if args.feature_dump:
        from frost.stream.feature_dump import FeatureDumper
        dumper = FeatureDumper(
            args.feature_dump, benchmark="full_libri_bench", run_signature=sig, stats_enabled=True,
            meta_extra={"config_name": cfg.name, "conv_halo": halo_mode, "threads": args.threads,
                        "final_pass": args.final_pass, "rescue": sess.rescue_mode,
                        "splits": want_splits, "limit": args.limit or None})
        dumper.attach(sess, collect_join_stats=True)
        print(f"[bench] feature dump -> {dumper.path} (meta {dumper.meta_path.name}, "
              f"done {dumper.done_path.name}; tdt_join_stats=True)", flush=True)
    print(f"[bench] model loaded in {time.perf_counter() - t_load0:.2f}s "
          f"(config={cfg.name} Q={sess.encoder.core_q} A={sess.encoder.lookahead} "
          f"L={sess.encoder.left_cache} W={sess.encoder.cache_window} conv_halo={halo_mode} "
          f"rescue={sess.rescue_mode} "
          f"graph_opts={'+'.join(sess.encoder.graph_opts) or 'reference'} "
          f"iobinding={sess.encoder.iobinding_stats.get('active')})", flush=True)

    t_all0 = time.perf_counter()
    total_audio_done = 0.0
    total_utts_done = 0
    try:
        import psutil as _psutil  # optional: RSS logging in progress lines
        _proc = _psutil.Process()
        def _rss_mb() -> int:
            return int(_proc.memory_info().rss // (1024 * 1024))
    except Exception:  # noqa: BLE001
        def _rss_mb() -> int:
            return -1

    def _run_one_utt(x, uid=None, idx=None, split=None):
        """feed_audio+finish for one utterance; retry from a clean session state on MemoryError."""
        last_err = None
        for attempt in range(3):
            sess.reset()
            if dumper is not None:
                # fresh buffer per attempt; rows are only flushed by end_utterance() after success
                dumper.begin_utterance(utt_id=uid, utt_key=f"{split}:{idx}", idx=int(idx),
                                       parent_id=None, extra={"split": split})
            try:
                r = sess.feed_audio(x)
                f = sess.finish()
                return r, f, attempt
            except MemoryError as e:  # transient system/arena memory pressure in whole-file refinement
                last_err = e
                gc.collect()
                time.sleep(1.0 + attempt)
        raise last_err

    for split, fname, full_n in SPLITS:
        if split not in want_splits:
            continue
        ckpt_path = ckpt_dir / f"{split}.jsonl"
        done = _load_ckpt(ckpt_path)
        n_target = min(full_n, args.limit) if args.limit else full_n
        done_audio_s = float(sum(float(r.get("dur_s", 0.0)) for r in done.values() if r["idx"] < n_target))
        print(f"[bench] {split}: {len(done)}/{n_target} in checkpoint ({done_audio_s/3600:.2f}h audio); "
              f"iterating {fname} | rss {_rss_mb()} MB", flush=True)
        processed_this = 0
        with ckpt_path.open("a", encoding="utf-8") as fck:
            for idx, uid, raw_audio, ref in _iter_parquet(libri / fname, {"id"}):
                if idx >= n_target:
                    break
                if idx in done:
                    continue
                x = _decode_audio(raw_audio)
                t0 = time.perf_counter()
                res, fin, n_attempts = _run_one_utt(x, uid, idx, split)
                wall = time.perf_counter() - t0
                if n_attempts:
                    print(f"[bench] {split} idx={idx} recovered from MemoryError after {n_attempts} retries", flush=True)
                chunks = list(res.chunks) + list(fin.chunks)
                if dumper is not None:
                    # append rows + done marker BEFORE the checkpoint row: a crash in between
                    # re-runs this utterance on resume and the done marker prevents duplicates
                    dumper.end_utterance(chunks)
                enc_s = float(sum(c.enc_s for c in chunks))
                dec_s = float(sum(c.dec_s for c in chunks))
                rec = {
                    "split": split,
                    "idx": int(idx),
                    "id": uid,
                    "config_name": cfg.name,
                    "conv_halo": halo_mode,
                    "graph_opts": list(sess.encoder.graph_opts),
                    "dur_s": float(len(x)) / 16000.0,
                    "wall_s": float(wall),
                    "enc_s": enc_s,
                    "dec_s": dec_s,
                    "n_chunks": len(chunks),
                    "chunk_ms": [round(float(c.enc_s * 1000.0), 3) for c in chunks],
                    "n_tokens": int(len(sess.tokens)),
                    "ref": ref,
                    "text": sess.text,
                    "stream_text": sess.stream_text,
                    "text_source": sess.text_source,
                    "collapse_alert": fin.collapse_alert,
                    "collapse_cancelled": bool(getattr(fin, "collapse_cancelled", False)),
                    "fallback_elapsed_s": sess.fallback_elapsed_s,
                    "rescued": bool(sess.rescued),
                    "rescue_count": int(sess.rescue_count),
                    "rescue_events": sess.rescue_events,
                }
                if n_attempts:
                    rec["memory_retries"] = n_attempts
                done[int(idx)] = rec
                fck.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fck.flush()
                processed_this += 1
                total_audio_done += rec["dur_s"]
                total_utts_done += 1
                if processed_this % 100 == 0:
                    gc.collect()
                if processed_this % max(1, args.progress_every) == 0:
                    el = time.perf_counter() - t_all0
                    rtf = el / total_audio_done if total_audio_done else 0.0
                    rem_audio = (3600.0 * 5.4 + 3600.0 * 5.1) - done_audio_s - total_audio_done
                    eta_min = (rem_audio * rtf / 60.0) if rtf else 0.0
                    print(f"[bench] {split} idx={idx} done={len(done)}/{n_target} | total {total_utts_done} utts "
                          f"{total_audio_done/3600:.2f}h audio | elapsed {el/60:.1f}m | rtf {rtf:.4f} | ETA ~{eta_min:.0f}m | "
                          f"rss {_rss_mb()} MB", flush=True)

    # ---------------- aggregate metrics ----------------
    summary: dict = {
        "benchmark": f"LibriSpeech test-clean+test-other FULL (Frost {cfg.name} streaming; conv_halo={halo_mode})",
        "config": {
            "config_name": cfg.name,
            "engine": (f"StatefulParakeetSession config={cfg.name} (Q={sess.encoder.core_q} core, "
                       f"A={sess.encoder.lookahead} lookahead, L={sess.encoder.left_cache}, "
                       f"W={sess.encoder.cache_window}, conv_halo={halo_mode})"),
            "conv_halo": halo_mode,
            "graph_opts": list(sess.encoder.graph_opts),
            "normalizer": "running (block-causal aligned Welford; live default, true streaming)",
            "final_pass": (f"{args.final_pass} (collapse fallback stays active"
                           + ("; smart refines digits or duration >= 6 s)" if args.final_pass == "smart" else ")")),
            "rescue": (f"{sess.rescue_mode} (wave-14 online local rewind + conv-halo quarantine; "
                       f"fallback only if rescue validation fails)"),
            "provisional": False,
            "structure": False,
            "threads": args.threads,
            "precision": "int8 ONNX (Parakeet-TDT-0.6B-v2) + incremental greedy TDT",
            "hardware": "Intel Core i3-1115G4 (2 cores / 4 threads), 8 GB RAM, no GPU; Windows",
            "feed_mode": "chunked streaming via StatefulParakeetSession.feed_audio (unpaced, as fast as possible)",
        },
        "max_utts_per_split": args.limit or None,
        "splits": {},
        "combined": {},
    }
    combined_rows: list[dict] = []
    for split, fname, full_n in SPLITS:
        if split not in want_splits:
            continue
        rows = [rec for rec in _load_ckpt(ckpt_dir / f"{split}.jsonl").values()]
        rows.sort(key=lambda r: r["idx"])
        rows = [r for r in rows if (not args.limit) or r["idx"] < args.limit]
        if not rows:
            continue
        combined_rows.extend(rows)
        entry = {
            "n_rows_total_in_split": len(rows),
            "expected_full_n": full_n,
            "timing": _timing_metrics(rows),
            "effective_text": _metrics(rows, "text", whisper_norm),
            "stream_text": _metrics(rows, "stream_text", whisper_norm),
        }
        summary["splits"][split] = entry
        wt = entry["effective_text"]["whisper_wer"]
        st = entry["effective_text"]["frost"]
        tm = entry["timing"]
        print(f"[bench] {split} DONE n={len(rows)}: whisper pooled WER {wt['pooled_wer']*100:.2f}% CER {wt['pooled_cer']*100:.2f}% | "
              f"frost WER {st['corpus_wer']*100:.2f}% CER {st['corpus_cer']*100:.2f}% | "
              f"enc RTF {tm['enc_rtf']:.4f} e2e RTF {tm['rtf']:.4f} (streaming-only {tm['rtf_streaming_only']:.4f}; "
              f"final-pass {tm['final_pass_utts']} utts {tm['final_pass_elapsed_s']/60:.1f} min "
              f"{100*(tm['final_pass_wall_frac'] or 0):.1f}% wall) chunks {tm['n_chunks']} "
              f"chunk_ms mean {tm['chunk_ms_mean']:.1f} p95 {tm['chunk_ms_p95']:.1f} | fallback {tm['fallback_utts']} "
              f"| rescued {tm['rescued_utts']} utts/{tm['rescue_events']} events", flush=True)

    if combined_rows:
        summary["combined"] = {
            "n_rows_total": len(combined_rows),
            "timing": _timing_metrics(combined_rows),
            "effective_text": _metrics(combined_rows, "text", whisper_norm),
            "stream_text": _metrics(combined_rows, "stream_text", whisper_norm),
        }
        wt = summary["combined"]["effective_text"]["whisper_wer"]
        st = summary["combined"]["effective_text"]["frost"]
        tm = summary["combined"]["timing"]
        print(f"[bench] COMBINED n={len(combined_rows)}: whisper WER {wt['pooled_wer']*100:.2f}% CER {wt['pooled_cer']*100:.2f}% | "
              f"frost WER {st['corpus_wer']*100:.2f}% CER {st['corpus_cer']*100:.2f}% | "
              f"e2e RTF {tm['rtf']:.4f} (streaming-only {tm['rtf_streaming_only']:.4f}; final-pass "
              f"{tm['final_pass_utts']} utts {tm['final_pass_elapsed_s']/60:.1f} min {100*(tm['final_pass_wall_frac'] or 0):.1f}% wall) | "
              f"total wall {tm['wall_s']/60:.1f} min audio {tm['audio_s']/3600:.2f} h", flush=True)

    if dumper is not None:
        summary["feature_dump"] = {
            "path": str(dumper.path), "meta_path": str(dumper.meta_path),
            "done_path": str(dumper.done_path), "n_rows_written_this_run": int(dumper.n_rows_written),
            "tdt_join_stats": True,
            "note": ("optional per-chunk feature sidecar; checkpoint run_signature is unchanged and "
                     "default decoding is bit-identical (stats read from existing joiner logits)"),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out_json)
    print(f"[bench] wrote {out_json} (elapsed { (time.perf_counter()-t_all0)/60:.1f} min)", flush=True)
    if dumper is not None:
        dumper.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
