#!/usr/bin/env python3
"""Offline whole-file per-chunk baseline on Earnings22-Cleaned-AA-chunked (same manifest as streaming).

Runs the same frozen Parakeet-TDT-0.6B-v2 int8 checkpoint (whole-file single-shot encoder +
batch greedy TDT, utterance-normalized mel) independently on each of the 341 chunk WAVs,
then concatenates chunk hypotheses per parent call and scores exactly like
experiments/earnings22_aa_bench.py (Whisper normalizer, AA duration-weighted WER).
Purpose: apples-to-apples check of streaming vs its own offline base on the same data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_N = ROOT / "experiments" / "whisper_normalizer"
if _N.exists() and str(_N) not in sys.path:
    sys.path.insert(0, str(_N))

import numpy as np  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from frost.stream.stateful_encoder import (  # noqa: E402
    TDTDecoder, batch_tdt, build_encoder_session, mel_frontend, single_shot_encode,
)
from experiments.full_libri_bench import get_whisper_normalizer  # noqa: E402
from experiments.earnings22_aa_bench import ensure_metadata, ensure_audio, read_audio  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--progress-every", type=int, default=20)
    args = ap.parse_args(argv)
    tmp = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"
    cache = Path(args.cache_dir) if args.cache_dir else tmp / "earnings22_aa_chunked"
    ckpt = Path(args.ckpt) if args.ckpt else tmp / "earnings22_aa_offline_ckpt.jsonl"
    out_json = Path(args.out_json) if args.out_json else ROOT / "results" / "earnings22_aa_bench_offline.json"

    chunks, parents = ensure_metadata(cache)
    paths = ensure_audio(cache, chunks, workers=4)
    # keep the same deterministic order as streaming bench
    pids = sorted({c["parent_id"] for c in chunks})
    order = {pid: i for i, pid in enumerate(pids)}
    chunks.sort(key=lambda c: (order[c["parent_id"]], int(c["chunk_index"])))
    for i, c in enumerate(chunks):
        c["_ordinal"] = i

    done = {}
    if ckpt.exists():
        for line in ckpt.open(encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    done[int(r["chunk_ordinal"])] = r
                except Exception:  # noqa: BLE001
                    pass
    print(f"[earn-offline] {len(done)}/{len(chunks)} chunks in checkpoint", flush=True)

    t_load = time.perf_counter()
    enc = build_encoder_session(threads=args.threads)
    tdt = TDTDecoder(threads=args.threads)
    print(f"[earn-offline] model ready in {time.perf_counter()-t_load:.1f}s", flush=True)
    t0 = time.perf_counter()
    proc = 0
    with ckpt.open("a", encoding="utf-8") as fck:
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            pass
        for c in chunks:
            ordn = c["_ordinal"]
            if ordn in done:
                continue
            x = read_audio(paths[c["file_name"]])
            ts = time.perf_counter()
            mel = mel_frontend(x)
            frames = single_shot_encode(enc, mel)
            text, joins = batch_tdt(tdt, frames)
            wall = time.perf_counter() - ts
            rec = {
                "chunk_ordinal": ordn, "id": c["id"], "parent_id": c["parent_id"],
                "chunk_index": int(c["chunk_index"]), "duration": float(c["duration"]),
                "dur_s": float(len(x)) / 16000.0, "wall_s": float(wall),
                "text": text, "n_tokens": len(text.split()), "mode": "offline_whole_file_per_chunk",
            }
            done[ordn] = rec
            fck.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fck.flush()
            proc += 1
            if proc % max(1, args.progress_every) == 0:
                print(f"[earn-offline] {len(done)}/{len(chunks)} chunks, elapsed {time.perf_counter()-t0:.1f}s", flush=True)

    # aggregate exactly like streaming bench
    wn = get_whisper_normalizer()
    rows = sorted(done.values(), key=lambda r: r["chunk_ordinal"])
    by = {}
    for r in rows:
        by.setdefault(r["parent_id"], []).append(r)
    pids = sorted(by.keys(), key=lambda pid: min(r["chunk_ordinal"] for r in by[pid]))
    parents_out = []
    tot_e = tot_w = 0
    for pid in pids:
        prows = sorted(by[pid], key=lambda r: r["chunk_index"])
        ref = parents[pid]["transcript"]
        hyp = " ".join((r.get("text") or "").strip() for r in prows if (r.get("text") or "").strip())
        rn, hn = wn(ref), wn(hyp)
        rw, hw = rn.split(), hn.split()
        e = Levenshtein.distance(rw, hw)
        ce = Levenshtein.distance(rn, hn)
        pdur = float(parents[pid]["duration"])
        tot_e += e
        tot_w += len(rw)
        parents_out.append({
            "parent_id": pid, "n_chunks": len(prows), "parent_duration_s": pdur,
            "ref_words": len(rw), "edits": e, "wer": e / len(rw) if rw else None,
            "cer": ce / len(rn) if rn else None, "hyp": hyp,
        })
    audio = sum(r["dur_s"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    tpd = sum(p["parent_duration_s"] for p in parents_out)
    weighted = sum(p["parent_duration_s"] * p["wer"] for p in parents_out) / tpd if tpd else None
    summary = {
        "benchmark": "Earnings22-Cleaned-AA-chunked — offline whole-file per-chunk baseline (same manifest)",
        "mode": "offline whole-file single-shot encoder + batch greedy TDT, utterance-normalized mel, per chunk independently; parent concatenation + AA duration-weighted WER, Whisper normalizer",
        "n_chunks": len(rows), "chunk_audio_h": audio / 3600.0,
        "wall_s": wall, "rtf": wall / audio if audio else None,
        "weighted_wer": weighted, "pooled_wer": tot_e / tot_w if tot_w else None,
        "pooled_ref_words": tot_w, "parents": parents_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[earn-offline] ===== offline whole-file per-chunk baseline =====", flush=True)
    for p in parents_out:
        print(f" parent {p['parent_id']}: chunks={p['n_chunks']} WER={p['wer']*100:.2f}% CER={p['cer']*100:.2f}% edits={p['edits']}/{p['ref_words']}", flush=True)
    print(f" WEIGHTED WER: {weighted*100:.3f}% | pooled {100*tot_e/tot_w:.3f}% | wall {wall/60:.1f} min | RTF {wall/audio:.4f}", flush=True)
    print(f"[earn-offline] wrote {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
