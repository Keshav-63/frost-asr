#!/usr/bin/env python3
"""Earnings22-Cleaned-AA-chunked benchmark (Artificial Analysis chunked set).

Dataset: ArtificialAnalysis/Earnings22-Cleaned-AA-chunked (341 chunks, 6 parent
earnings calls, ~1.917 h audio, Apache-2.0).  Per AA methodology:
  * transcribe each chunk independently with the streaming engine,
  * concatenate chunk transcripts back into their parent call (chunk_index order),
  * score WER/CER against the parent call cleaned transcript (Whisper normalizer),
  * report audio-duration-weighted WER across the 6 parent calls + pooled WER.

Usage:
  python experiments/earnings22_aa_bench.py --threads 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_NORM_ROOT = ROOT / "experiments" / "whisper_normalizer"
if _NORM_ROOT.exists() and str(_NORM_ROOT) not in sys.path:
    sys.path.insert(0, str(_NORM_ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from frost.stream.stateful_encoder import StatefulParakeetSession, get_stream_config, normalize_halo_mode  # noqa: E402
from frost.wer import _edit_distance  # noqa: E402
from experiments.full_libri_bench import get_whisper_normalizer  # noqa: E402

DATASET = "ArtificialAnalysis/Earnings22-Cleaned-AA-chunked"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main"
META_URL = f"https://huggingface.co/datasets/{DATASET}/raw/main/earnings22_cleaned_aa_chunked_v1.jsonl"
PARENT_URL = "https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA/raw/main/earnings22_cleaned_aa_v1.jsonl"


def _fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "frost-asr-bench"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _tmp_root() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"


def ensure_metadata(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    cpath = cache / "earnings22_cleaned_aa_chunked_v1.jsonl"
    ppath = cache / "earnings22_cleaned_aa_v1.jsonl"
    if not cpath.exists():
        cpath.write_bytes(_fetch_bytes(META_URL))
    if not ppath.exists():
        ppath.write_bytes(_fetch_bytes(PARENT_URL))
    chunks = [json.loads(l) for l in cpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    parents = {r["id"]: r for r in (json.loads(l) for l in ppath.read_text(encoding="utf-8").splitlines() if l.strip())}
    return chunks, parents


def ensure_audio(cache: Path, chunks: list[dict], workers: int = 8) -> dict[str, Path]:
    adir = cache / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in chunks if not (adir / c["file_name"]).exists() or (adir / c["file_name"]).stat().st_size == 0]

    def dl(c: dict):
        fn = c["file_name"]
        dst = adir / fn
        url = f"{BASE_URL}/audio/{fn}"
        last_exc = None
        for attempt in range(4):
            try:
                data = _fetch_bytes(url, timeout=180)
                if len(data) < 500:
                    raise IOError(f"short download {len(data)} bytes")
                tmp = dst.with_suffix(dst.suffix + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, dst)
                return fn, len(data)
            except Exception as e:  # noqa: BLE001 - retry transient HF/socket timeouts
                last_exc = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"download failed for {fn}: {last_exc!r}")

    t0 = time.perf_counter()
    print(f"[earn22] audio: {len(chunks)-len(todo)}/{len(chunks)} present, downloading {len(todo)} ...", flush=True)
    if todo:
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for fn, sz in ex.map(dl, todo):
                done += 1
                if done % 40 == 0 or done == len(todo):
                    print(f"[earn22] downloaded {done}/{len(todo)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return {c["file_name"]: adir / c["file_name"] for c in chunks}


def read_audio(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    if int(sr) != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), 16000)
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def _run_signature(cfg, cfg_name: str, halo_mode: str, encoder, rescue: str = "off", final_pass: str = "off") -> dict:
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
    out: dict[int, dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                out[int(r["chunk_ordinal"])] = r
    return out


def _lev(a, b) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(a, b))
    except Exception:  # noqa: BLE001 - fallback when rapidfuzz is absent
        return _edit_distance(a, b)


def _wer_cer(ref: str, hyp: str, wn) -> tuple[int, int, int, int]:
    rn, hn = wn(ref), wn(hyp)
    rw, hw = rn.split(), hn.split()
    return _lev(rw, hw), len(rw), _lev(rn, hn), len(rn)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--download-workers", type=int, default=4)
    ap.add_argument("--progress-every", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config", default="U24",
                    help="stream config preset (U24, U24H14, U20H, U22H, U24H, U20M, U24M, ...)")
    ap.add_argument("--conv-halo", default=None,
                    help="override conv halo mode: none | mean | mean_tailgate (default: from config)")
    ap.add_argument("--rescue", default="auto", choices=["auto", "off", "rewind"],
                    help="wave-14 online collapse rescue mode (default auto = rewind when graph has conv_halo)")
    ap.add_argument("--final-pass", default="off", choices=["off", "auto", "always", "smart", "digit"],
                    help="stop-time whole-file refinement gate (default off; digit = finance/long-chunk profile)")
    ap.add_argument("--feature-dump", default=None, metavar="PATH",
                    help="optional per-chunk feature dump JSONL sidecar (default None = off, zero behavior change). "
                         "Meta/done sidecars are written next to PATH; use a wave15/ path, e.g. "
                         "%%LOCALAPPDATA%%/Temp/opencode/wave15/task04_earnings22_features.jsonl")
    args = ap.parse_args(argv)
    cfg = get_stream_config(args.config)   # validate before any download
    if args.conv_halo is not None:
        normalize_halo_mode(args.conv_halo)

    tmp = _tmp_root()
    cache = Path(args.cache_dir) if args.cache_dir else tmp / "earnings22_aa_chunked"
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else tmp / "earnings22_aa_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json) if args.out_json else ROOT / "results" / "earnings22_aa_bench.json"

    chunks, parents = ensure_metadata(cache)
    # deterministic processing order: parent order by id, chunk_index ascending
    chunk_pids = sorted({c["parent_id"] for c in chunks})
    parent_order = {pid: i for i, pid in enumerate(chunk_pids)}
    chunks.sort(key=lambda c: (parent_order[c["parent_id"]], int(c["chunk_index"])))
    if args.limit:
        chunks = chunks[: args.limit]
    for i, c in enumerate(chunks):
        c["_ordinal"] = i
    audio_paths = ensure_audio(cache, chunks, workers=args.download_workers)
    total_audio = sum(float(c["duration"]) for c in chunks)
    print(f"[earn22] {len(chunks)} chunks, {len(chunk_pids)} parents, {total_audio/3600:.3f} h audio", flush=True)

    whisper_norm = get_whisper_normalizer()
    t_load = time.perf_counter()
    sess = StatefulParakeetSession.from_pretrained(
        config=cfg, normalizer="running", threads=args.threads, final_pass=args.final_pass,
        provisional_enabled=False, structure_enabled=False, conv_halo=args.conv_halo, rescue=args.rescue,
    )
    halo_mode = normalize_halo_mode(sess.encoder.conv_halo)
    sig = _run_signature(cfg, args.config, halo_mode, sess.encoder, sess.rescue_mode, final_pass=args.final_pass)
    _check_ckpt_signature(ckpt_dir, sig)
    dumper = None
    if args.feature_dump:
        from frost.stream.feature_dump import FeatureDumper
        dumper = FeatureDumper(
            args.feature_dump, benchmark="earnings22_aa_bench", run_signature=sig, stats_enabled=True,
            meta_extra={"config_name": cfg.name, "conv_halo": halo_mode, "threads": args.threads,
                        "final_pass": args.final_pass, "rescue": sess.rescue_mode,
                        "limit": args.limit or None})
        dumper.attach(sess, collect_join_stats=True)
        print(f"[earn22] feature dump -> {dumper.path} (meta {dumper.meta_path.name}, "
              f"done {dumper.done_path.name}; tdt_join_stats=True)", flush=True)
    print(f"[earn22] model loaded in {time.perf_counter()-t_load:.2f}s "
          f"(config={cfg.name} Q={sess.encoder.core_q} A={sess.encoder.lookahead} "
          f"L={sess.encoder.left_cache} W={sess.encoder.cache_window} conv_halo={halo_mode} "
          f"rescue={sess.rescue_mode} "
          f"graph_opts={'+'.join(sess.encoder.graph_opts) or 'reference'})", flush=True)

    ckpt_path = ckpt_dir / "chunks.jsonl"
    done = _load_ckpt(ckpt_path)
    print(f"[earn22] checkpoint has {len(done)}/{len(chunks)} chunks", flush=True)
    t0_all = time.perf_counter()
    processed = 0
    audio_done = 0.0
    with ckpt_path.open("a", encoding="utf-8") as fck:
        for c in chunks:
            ordn = c["_ordinal"]
            if ordn in done:
                continue
            x = read_audio(audio_paths[c["file_name"]])
            sess.reset()
            if dumper is not None:
                dumper.begin_utterance(utt_id=c["id"],
                                       utt_key=f"{c['parent_id']}:{int(c['chunk_index'])}",
                                       idx=int(c["chunk_index"]), parent_id=c["parent_id"],
                                       extra={"ordinal": int(ordn)})
            ts = time.perf_counter()
            res = sess.feed_audio(x)
            fin = sess.finish()
            wall = time.perf_counter() - ts
            chunks_res = list(res.chunks) + list(fin.chunks)
            if dumper is not None:
                # append rows + done marker BEFORE the checkpoint row (resume-safe, no duplicates)
                dumper.end_utterance(chunks_res)
            rec = {
                "chunk_ordinal": ordn,
                "id": c["id"],
                "parent_id": c["parent_id"],
                "chunk_index": int(c["chunk_index"]),
                "file_name": c["file_name"],
                "config_name": cfg.name,
                "conv_halo": halo_mode,
                "graph_opts": list(sess.encoder.graph_opts),
                "chunk_start_seconds": c.get("chunk_start_seconds"),
                "chunk_end_seconds": c.get("chunk_end_seconds"),
                "duration": float(c["duration"]),
                "dur_s": float(len(x)) / 16000.0,
                "wall_s": float(wall),
                "enc_s": float(sum(ch.enc_s for ch in chunks_res)),
                "dec_s": float(sum(ch.dec_s for ch in chunks_res)),
                "n_chunks": len(chunks_res),
                "chunk_ms": [round(float(ch.enc_s * 1000.0), 3) for ch in chunks_res],
                "n_tokens": int(len(sess.tokens)),
                "text": sess.text,
                "stream_text": sess.stream_text,
                "text_source": sess.text_source,
                "collapse_alert": fin.collapse_alert,
                "fallback_elapsed_s": sess.fallback_elapsed_s,
                "rescued": bool(sess.rescued),
                "rescue_count": int(sess.rescue_count),
                "rescue_events": sess.rescue_events,
            }
            done[ordn] = rec
            fck.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fck.flush()
            processed += 1
            audio_done += rec["dur_s"]
            if processed % max(1, args.progress_every) == 0:
                el = time.perf_counter() - t0_all
                rtf = el / audio_done if audio_done else 0.0
                eta = max(0.0, (total_audio - audio_done)) * rtf / 60.0
                print(f"[earn22] {len(done)}/{len(chunks)} chunks | {audio_done/60:.1f} min audio | "
                      f"elapsed {el/60:.1f}m | rtf {rtf:.3f} | ETA ~{eta:.1f}m", flush=True)

    # ---------------- aggregate per parent ----------------
    rows = sorted(done.values(), key=lambda r: r["chunk_ordinal"])
    by_parent: dict[str, list[dict]] = {}
    for r in rows:
        by_parent.setdefault(r["parent_id"], []).append(r)

    parent_results = []
    tot_w = tot_e = 0
    for pid in chunk_pids:
        if pid not in by_parent and not args.limit:
            continue
        prows = sorted(by_parent.get(pid, []), key=lambda r: r["chunk_index"])
        ref = parents.get(pid, {}).get("transcript", "")
        hyp_eff = " ".join((r["text"] or "").strip() for r in prows if (r["text"] or "").strip())
        hyp_stream = " ".join((r["stream_text"] or "").strip() for r in prows if (r["stream_text"] or "").strip())
        ew, rw, ec, rc = _wer_cer(ref, hyp_eff, whisper_norm)
        sw, srw, sc, src = _wer_cer(ref, hyp_stream, whisper_norm)
        pdur = float(parents.get(pid, {}).get("duration") or sum(r["dur_s"] for r in prows))
        tot_w += rw
        tot_e += ew
        parent_results.append({
            "parent_id": pid, "n_chunks": len(prows),
            "parent_duration_s": pdur,
            "chunk_audio_s": sum(r["dur_s"] for r in prows),
            "ref_words": rw, "ref_chars": rc,
            "effective": {"wer": ew / rw if rw else None, "edits": ew, "cer": ec / rc if rc else None, "cer_edits": ec,
                          "hyp": hyp_eff},
            "pure_streaming": {"wer": sw / srw if srw else None, "edits": sw, "cer": sc / src if src else None,
                               "hyp": hyp_stream},
            "fallback_chunks": sum(1 for r in prows if r.get("text_source") != "streaming"),
            "text_sources": {s: sum(1 for r in prows if r.get("text_source") == s) for s in set(r.get("text_source") for r in prows)},
        })

    audio = sum(float(r["dur_s"]) for r in rows)
    wall = sum(float(r["wall_s"]) for r in rows)
    enc = sum(float(r["enc_s"]) for r in rows)
    dec = sum(float(r["dec_s"]) for r in rows)
    all_ms = [v for r in rows for v in r.get("chunk_ms", [])]
    arr = np.asarray(all_ms, dtype=np.float64) if all_ms else np.zeros(0)
    total_parent_dur = sum(p["parent_duration_s"] for p in parent_results)
    weighted_eff = sum(p["parent_duration_s"] * p["effective"]["wer"] for p in parent_results) / total_parent_dur if total_parent_dur else None
    weighted_stream = sum(p["parent_duration_s"] * p["pure_streaming"]["wer"] for p in parent_results) / total_parent_dur if total_parent_dur else None
    summary = {
        "benchmark": "Earnings22-Cleaned-AA-chunked (Artificial Analysis chunked ASR set)",
        "dataset": DATASET,
        "method": (f"Per AA methodology: chunk transcripts concatenated per parent call, WER/CER vs parent cleaned "
                   f"transcript, audio-duration-weighted across parent calls; Whisper EnglishTextNormalizer (HF "
                   f"open_asr_leaderboard vendored); per-chunk independent streaming; config={cfg.name} "
                   f"conv_halo={halo_mode} running norm final_pass={args.final_pass} collapse fallback + zero-output guard active."),
        "config": {
            "config_name": cfg.name,
            "engine": (f"StatefulParakeetSession config={cfg.name} (Q={sess.encoder.core_q}, "
                       f"A={sess.encoder.lookahead}, L={sess.encoder.left_cache}, "
                       f"W={sess.encoder.cache_window}, conv_halo={halo_mode})"),
            "conv_halo": halo_mode,
            "graph_opts": list(sess.encoder.graph_opts), "normalizer": "running (block-causal aligned Welford)",
            "rescue": f"{sess.rescue_mode} (wave-14 online local rewind + conv-halo quarantine)",
            "final_pass": args.final_pass, "threads": args.threads, "precision": "int8 ONNX + greedy TDT",
            "hardware": "Intel Core i3-1115G4 (2 cores/4 threads), 8 GB RAM, no GPU, Windows",
        },
        "n_chunks": len(rows), "n_parents": len(parent_results),
        "chunk_audio_s": audio, "chunk_audio_h": audio / 3600.0, "parent_duration_s": total_parent_dur,
        "timing": {
            "wall_s": wall, "e2e_rtf": wall / audio if audio else None, "enc_s": enc, "dec_s": dec,
            "enc_rtf": enc / audio if audio else None, "dec_rtf": dec / audio if audio else None,
            "chunks": sum(r["n_chunks"] for r in rows),
            "chunk_ms_mean": float(arr.mean()) if arr.size else None,
            "chunk_ms_p50": float(np.percentile(arr, 50)) if arr.size else None,
            "chunk_ms_p95": float(np.percentile(arr, 95)) if arr.size else None,
            "chunk_ms_max": float(arr.max()) if arr.size else None,
            "fallback_chunks": sum(1 for r in rows if r.get("text_source") != "streaming"),
            "fallback_elapsed_s": float(sum(float(r.get("fallback_elapsed_s") or 0) for r in rows)),
            "rescued_chunks": int(sum(1 for r in rows if r.get("rescued") or int(r.get("rescue_count") or 0) > 0)),
            "rescue_events": int(sum(int(r.get("rescue_count") or 0) for r in rows)),
            "text_source_counts": {s: sum(1 for r in rows if r.get("text_source") == s) for s in set(r.get("text_source") for r in rows)},
        },
        "weighted_wer_effective": weighted_eff,
        "weighted_wer_pure_streaming": weighted_stream,
        "pooled_wer_effective": tot_e / tot_w if tot_w else None,
        "pooled_ref_words": tot_w,
        "parents": parent_results,
    }
    if dumper is not None:
        summary["feature_dump"] = {
            "path": str(dumper.path), "meta_path": str(dumper.meta_path),
            "done_path": str(dumper.done_path), "n_rows_written_this_run": int(dumper.n_rows_written),
            "tdt_join_stats": True,
            "note": ("optional per-chunk feature sidecar; checkpoint run_signature is unchanged and "
                     "default decoding is bit-identical (stats read from existing joiner logits)"),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmpf = out_json.with_suffix(out_json.suffix + ".tmp")
    tmpf.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmpf, out_json)
    if dumper is not None:
        dumper.close()

    print("\n[earn22] ===== Earnings22-Cleaned-AA-chunked results =====", flush=True)
    for p in parent_results:
        print(f" parent {p['parent_id']}: chunks={p['n_chunks']} dur={p['parent_duration_s']:.1f}s "
              f"WER eff={p['effective']['wer']*100:.2f}% pure={p['pure_streaming']['wer']*100:.2f}% "
              f"edits {p['effective']['edits']}/{p['ref_words']} fallbacks={p['fallback_chunks']}", flush=True)
    print(f" WEIGHTED WER (AA method, duration-weighted): effective {weighted_eff*100:.3f}% | pure streaming {weighted_stream*100:.3f}%", flush=True)
    print(f" POOLED WER (edits/words): effective {100*tot_e/tot_w:.3f}% (edits {tot_e}/{tot_w})", flush=True)
    print(f" timing: audio {audio/60:.1f} min, wall {wall/60:.1f} min, e2e RTF {wall/audio:.4f}, enc RTF {enc/audio:.4f}, "
          f"chunk ms mean/p50/p95/max {arr.mean():.1f}/{np.percentile(arr,50):.1f}/{np.percentile(arr,95):.1f}/{arr.max():.1f}, "
          f"fallback chunks {summary['timing']['fallback_chunks']}", flush=True)
    print(f"[earn22] wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
