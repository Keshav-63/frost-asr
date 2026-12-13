#!/usr/bin/env python3
"""CONTROL density probe: streaming-trained Zipformer2-CTC (Candidate A).

Same question as probe_density_whisper.py, but the model was trained with
causal/chunk masks (`causal=True` config in the checkpoint). If the probe
harness is valid, old encoder positions far from the cut should be
(near-)unchanged when 320 ms is appended — unlike the global Whisper encoder.
Adapted from the prior session's scripts/test_streaming_a.py (VM ~/icefall).

Reports final-encoder-output change only (Zipformer stacks make per-layer
comparisons non-trivial; the control question is binary: causal vs global).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
import time
import wave
from pathlib import Path

import numpy as np
import torch

LOG_EPS = math.log(1e-10)
BUCKETS = [(0, 5), (5, 15), (15, 40), (40, 100), (100, 10**9)]


def read_wav16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        idx = np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def build_model(ckpt: Path):
    import sys

    sys.path.insert(0, "/home/keshav/icefall")
    sys.path.insert(0, "/home/keshav/icefall/egs/librispeech/ASR/zipformer")
    from train import add_model_arguments, get_model, get_params

    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args([])
    p = get_params()
    p.update(vars(args))
    for k, v in cfg.items():
        setattr(p, k, v)
    p.causal = True
    p.use_ctc = True
    p.use_transducer = False
    if hasattr(p, "use_attention_decoder"):
        p.use_attention_decoder = False
    model = get_model(p)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"[zprobe] load missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


def encode(model, fbank, samples: np.ndarray) -> torch.Tensor:
    from icefall.utils import make_pad_mask

    feats = fbank.extract(torch.from_numpy(samples), 16000)
    feat = torch.as_tensor(np.asarray(feats), dtype=torch.float32).unsqueeze(0)
    flens = torch.tensor([feat.shape[1]]) + 30
    feat = torch.nn.functional.pad(feat, (0, 0, 0, 30), value=LOG_EPS)
    with torch.no_grad():
        x, xl = model.encoder_embed(feat, flens)
        mask = make_pad_mask(xl)
        x = x.permute(1, 0, 2)
        enc, el = model.encoder(x, xl, mask)
        enc = enc.permute(1, 0, 2)
    return enc[0].float(), int(el[0]) if hasattr(el, "__len__") else int(el)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--append-ms", type=int, default=320)
    ap.add_argument("--cut-frac", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from lhotse import Fbank, FbankConfig

    fbank = Fbank(FbankConfig(num_mel_bins=80))
    model = build_model(Path(args.ckpt))
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    append_n = int(args.append_ms * 16)
    rows = []
    for wav in wavs:
        x = read_wav16(wav)
        cut = int(len(x) * args.cut_frac)
        if cut < 16000 or cut + append_n >= len(x):
            print(f"[zprobe] skip {wav.name} len={len(x)}", flush=True)
            continue
        t0 = time.perf_counter()
        enc_a, el_a = encode(model, fbank, x[:cut])
        enc_b, _ = encode(model, fbank, x[: cut + append_n])
        n_old = min(el_a, enc_a.shape[0], enc_b.shape[0])
        a0, b0 = enc_a[:n_old], enc_b[:n_old]
        rel = (a0 - b0).norm(dim=-1) / a0.norm(dim=-1).clamp(min=1e-9)
        cos = torch.nn.functional.cosine_similarity(a0, b0, dim=-1)
        for lo, hi in BUCKETS:
            idx = [p for p in range(n_old) if lo <= (n_old - 1 - p) < hi]
            if not idx:
                continue
            r, c = rel[idx], cos[idx]
            rows.append({
                "wav": wav.name, "layer": "final", "bucket": f"{lo}-{hi if hi < 10**9 else '+'}",
                "n_pos": len(idx),
                "frac_rel_gt_1pct": round(float((r > 0.01).float().mean()), 4),
                "frac_rel_gt_5pct": round(float((r > 0.05).float().mean()), 4),
                "frac_cos_lt_099": round(float((c < 0.99).float().mean()), 4),
                "mean_rel": round(float(r.mean()), 5),
                "enc_frames_old": n_old,
            })
        print(f"[zprobe] {wav.name} enc_old={n_old} probe={time.perf_counter()-t0:.1f}s "
              f"overall_mean_rel={float(rel.mean()):.5f}", flush=True)
        del enc_a, enc_b
        gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": "zipformer2-char-ctc candidate-A (causal-trained CONTROL)",
               "ckpt": str(args.ckpt), "append_ms": args.append_ms,
               "evidence_status": "MEASURED-LOCAL (VM, 1 thread)",
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               "rows": rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[zprobe] wrote {out_path} peakRSS={payload['peak_rss_mb']}MB rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
