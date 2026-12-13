#!/usr/bin/env python3
"""Phase-3 gate test: does freezing encoder states older than a horizon H
hurt Whisper WER? (stale-cache simulation at the WER level)

Per utterance:
  1. Run the encoder on growing mel prefixes (320 ms steps, 30 s-pad
     semantics as in the density probe) -> sequence of encoder outputs.
  2. For each horizon H (encoder frames; 1 frame = 20 ms): assemble an
     encoder output whose positions older than H are frozen at the value
     they had when they aged out, tail always from the latest prefix.
     H=None is full offline (final encoder output) = reference.
  3. Greedy-decode with the frozen Whisper decoder from each assembled
     output; report WER per H vs the offline decode of the same model.

If WER stays within ~+10% relative at H=100 (2 s) while encoders are only
re-run on new prefixes, horizon-limited repair is alive. If WER collapses
even at large H, frozen reflow is dead for this model class at WER level.

Run tiny first (fits the 842 MiB VM comfortably):
  python experiments/stale_horizon_whisper.py --model openai/whisper-tiny \
    --wav-dir ~/stt-research/data/bench/monsoon \
    --refs ~/stt-research/data/bench/monsoon_refs.json --limit 5 \
    --out results/stale_horizon_tiny.json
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

import numpy as np
import soundfile as sf
import torch

from frost.wer import corpus_wer  # noqa: E402
from probe_density_whisper import _pad3000, log_mel  # noqa: E402

HORIZONS = [0, 25, 50, 100, 250, None]  # encoder frames; None = offline/full


def load_model(name: str):
    from transformers import AutoModelForSpeechSeq2Seq, AutoTokenizer

    print(f"[stale] loading {name} ...", flush=True)
    t0 = time.perf_counter()
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            name, dtype=torch.float32, low_cpu_mem_usage=True, use_kernels=False)
    except TypeError:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            name, dtype=torch.float32, low_cpu_mem_usage=True)
    tok = AutoTokenizer.from_pretrained(name)
    core = getattr(model, "model", model)
    enc = core.encoder
    dec = core.decoder
    head = getattr(model, "lm_head", None) or getattr(model, "proj_out", None) \
        or getattr(core, "proj_out", None)
    if head is None:
        raise RuntimeError(f"no lm head: model attrs={[a for a in dir(model) if not a.startswith('_')]}")
    cfg = model.config
    start_id = int(getattr(cfg, "decoder_start_token_id", 50258))
    eos_id = int(getattr(cfg, "eos_token_id", 50257))
    print(f"[stale] loaded in {time.perf_counter()-t0:.1f}s start={start_id} eos={eos_id} "
          f"peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB", flush=True)
    model.eval()
    return model, enc, dec, head, tok, start_id, eos_id


@torch.no_grad()
def encode_all(enc, mel: torch.Tensor, floor: float, step_mel: int = 32):
    """Encoder outputs at growing prefixes. Returns (enc_seq, boundaries_mel)."""
    T = mel.shape[1]
    bounds = list(range(step_mel, T, step_mel)) + [T]
    seq = []
    for t in bounds:
        out = enc(_pad3000(mel[:, :t], floor), output_hidden_states=False)
        seq.append(out.last_hidden_state[0].float())  # (1500, d)
    return seq, bounds


def assemble(seq, bounds, horizon):
    """Frozen-prefix assembly for one horizon (None = full offline)."""
    if horizon is None:
        return seq[-1].clone()
    assembled = seq[-1].clone()
    locked_until = 0
    for enc_t, t_mel in zip(seq, bounds):
        new_lock = max(locked_until, t_mel // 2 - horizon)
        new_lock = min(new_lock, enc_t.shape[0])
        if new_lock > locked_until:
            # Copy ONLY the newly locked slice; earlier locked positions
            # must stay frozen at the values they locked with.
            assembled[locked_until:new_lock] = enc_t[locked_until:new_lock]
            locked_until = new_lock
        assembled[locked_until:] = enc_t[locked_until:]
    return assembled


@torch.no_grad()
def greedy_decode(dec, head, assembled, start_id: int, eos_id: int, max_new: int = 80) -> list[int]:
    enc_out = assembled.unsqueeze(0)
    ids = torch.tensor([[start_id]], dtype=torch.long)
    out_ids: list[int] = []
    for _ in range(max_new):
        res = dec(input_ids=ids, encoder_hidden_states=enc_out)
        logits = head(res.last_hidden_state[0, -1])
        nxt = int(torch.argmax(logits).item())
        if nxt == eos_id:
            break
        out_ids.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out_ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    model, enc, dec, head, tok, start_id, eos_id = load_model(args.model)

    per_h = {str(h): {"refs": [], "hyps": []} for h in HORIZONS}
    rows = []
    for wav in wavs:
        ref = refs.get(wav.stem, "")
        arr, sr = sf.read(str(wav), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        mel = log_mel(arr, sr)
        if mel.shape[1] < 200:
            print(f"[stale] skip {wav.name}: too short", flush=True)
            continue
        floor = float(mel.min())
        t0 = time.perf_counter()
        seq, bounds = encode_all(enc, mel, floor)
        enc_s = time.perf_counter() - t0
        row = {"id": wav.stem, "ref": ref, "mel_frames": int(mel.shape[1]), "enc_s": round(enc_s, 1)}
        full = seq[-1]
        for h in HORIZONS:
            asm = assemble(seq, bounds, h)
            ids = greedy_decode(dec, head, asm, start_id, eos_id, args.max_new)
            hyp = tok.decode(ids, skip_special_tokens=True).strip()
            key = str(h)
            per_h[key]["refs"].append(ref)
            per_h[key]["hyps"].append(hyp)
            rel = float(((asm - full).norm(dim=-1) / full.norm(dim=-1).clamp(min=1e-9)).mean())
            row[key] = {"hyp": hyp, "enc_mean_rel_vs_full": round(rel, 4)}
            del asm
        rows.append(row)
        print(f"[stale] {wav.name} mel={mel.shape[1]} enc={enc_s:.1f}s "
              f"offline_hyp={row['None']['hyp'][:60]!r}", flush=True)
        del seq, mel
        gc.collect()

    summary = {}
    for h, v in per_h.items():
        if v["refs"]:
            summary[h] = {"n": len(v["refs"]), "wer": round(corpus_wer(v["refs"], v["hyps"]), 4)}
        print(f"[stale] SUMMARY H={h}: {summary.get(h)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": args.model, "horizons_enc_frames": [str(h) for h in HORIZONS],
               "evidence_status": "MEASURED-LOCAL (VM, 1 thread)",
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               "summary_wer": summary, "rows": rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[stale] wrote {out_path} peakRSS={payload['peak_rss_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
