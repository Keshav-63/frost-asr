#!/usr/bin/env python3
"""Phase-3 test: per-layer tail recompute vs full encoder (Whisper).

For each utterance: full-encoder reference decode (WER), then streaming
tail-recompute at horizons {0, 50, 100, 250, None}:
  * None must match the full encoder output exactly (equivalence check)
  * WER per horizon (greedy decode, same decoder as stale_horizon test)
  * encoder wall time + positions-processed ratio vs one full forward

Run: python experiments/tail_recompute_test.py --model openai/whisper-tiny \
  --wav-dir ~/stt-research/data/bench/monsoon \
  --refs ~/stt-research/data/bench/monsoon_refs.json --limit 5 \
  --out results/tail_tiny.json
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile as sf
import torch

from frost.tail_encoder import TailRecomputeEncoder
from frost.wer import corpus_wer
from probe_density_whisper import _pad3000, log_mel
from stale_horizon_whisper import greedy_decode, load_model

HORIZONS = [0, 50, 100, 250, None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--step-mel", type=int, default=32, help="320ms mel steps")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    model, enc, dec, head, tok, start_id, eos_id = load_model(args.model)
    n_layers = len(enc.layers)

    per_h = {str(h): {"refs": [], "hyps": [], "tail_s": 0.0, "full_s": 0.0, "pos_ratio": []} for h in HORIZONS}
    rows = []
    for wav in wavs:
        ref = refs.get(wav.stem, "")
        arr, sr = sf.read(str(wav), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        mel = log_mel(arr, sr)
        if mel.shape[1] < 200:
            print(f"[tail] skip {wav.name}: too short", flush=True)
            continue
        floor = float(mel.min())
        T = mel.shape[1]
        bounds = list(range(args.step_mel, T, args.step_mel)) + [T]

        t0 = time.perf_counter()
        with torch.no_grad():
            full_out = enc(_pad3000(mel, floor)).last_hidden_state[0].float()
        full_s = time.perf_counter() - t0

        row = {"id": wav.stem, "ref": ref, "mel_frames": T, "full_enc_s": round(full_s, 2)}
        for h in HORIZONS:
            tail_enc = TailRecomputeEncoder(enc, h)
            t0 = time.perf_counter()
            out = None
            for t in bounds:
                out = tail_enc.push(_pad3000(mel[:, :t], floor), t)
            tail_s = time.perf_counter() - t0
            maxdiff = float((out[0].float() - full_out).abs().max())
            ids = greedy_decode(dec, head, out[0].float(), start_id, eos_id, 60)
            hyp = tok.decode(ids, skip_special_tokens=True).strip()
            # positions a single full forward processes: 1500 * n_layers
            pos_ratio = tail_enc.positions_processed / (1500 * n_layers * max(1, len(bounds)))
            key = str(h)
            per_h[key]["refs"].append(ref)
            per_h[key]["hyps"].append(hyp)
            per_h[key]["tail_s"] += tail_s
            per_h[key]["full_s"] += full_s
            per_h[key]["pos_ratio"].append(pos_ratio)
            row[key] = {"hyp": hyp, "maxdiff_vs_full": maxdiff,
                        "tail_enc_s": round(tail_s, 2), "pos_ratio_vs_full_per_push": round(pos_ratio, 4)}
            del tail_enc, out
            gc.collect()
        rows.append(row)
        print(f"[tail] {wav.name} full={full_s:.2f}s H=None maxdiff={row['None']['maxdiff_vs_full']:.2e} "
              f"H=100 hyp={row['100']['hyp'][:50]!r}", flush=True)
        del full_out, mel
        gc.collect()

    summary = {}
    for h, v in per_h.items():
        if v["refs"]:
            summary[h] = {
                "n": len(v["refs"]), "wer": round(corpus_wer(v["refs"], v["hyps"]), 4),
                "tail_enc_s_total": round(v["tail_s"], 1), "full_enc_s_total": round(v["full_s"], 1),
                "enc_speedup_vs_single_full": round(v["full_s"] / v["tail_s"], 2) if v["tail_s"] else None,
                "mean_pos_ratio_per_push": round(sum(v["pos_ratio"]) / len(v["pos_ratio"]), 4),
            }
        print(f"[tail] SUMMARY H={h}: {summary.get(h)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": args.model, "evidence_status": "MEASURED-LOCAL (VM, 1 thread)",
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               "note": "tail wall includes full-mel embedding conv per push (prototype); pos_ratio counts layer tail positions only",
               "summary": summary, "rows": rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[tail] wrote {out_path} peakRSS={payload['peak_rss_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
