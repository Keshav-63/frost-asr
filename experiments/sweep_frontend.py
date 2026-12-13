#!/usr/bin/env python3
"""Sweep frontend variants by manual decode sanity (nonblank + text)."""
import gc
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import soundfile as sf
import torch

from indic_stale import load_all

HOME = Path.home()
WAV = HOME / "stt-research/data/bench/mucs/598753_406yMKxIdSDHRf8H_0000.wav"


def logmel_variants(wave, fb, window):
    variants = {}
    for center in (True, False):
        spec = torch.stft(wave, n_fft=512, hop_length=160, win_length=400,
                          window=window, center=center, return_complex=True)
        for power in (1, 2):
            mag = spec.abs() ** power
            mel = torch.matmul(fb[0], mag)
            variants[f"center={center},pow={power},log"] = torch.log(mel + 1e-5)
            variants[f"center={center},pow={power},lin"] = mel
    out = {}
    for name, lm in variants.items():
        out[name] = lm
        mean = lm.mean(dim=-1, keepdim=True)
        std = lm.std(dim=-1, keepdim=True)
        out[name + "+normU"] = (lm - mean) / std
        stdp = lm.std(dim=-1, keepdim=True, unbiased=False)
        out[name + "+normP"] = (lm - mean) / stdp
    return out


def main() -> int:
    torch.set_num_threads(1)
    from frost.nemo_conformer import encoder_forward

    fb, window, sd_enc, ctc_w, ctc_b = load_all()
    tokens = [ln.split()[0] for ln in (HOME / "stt-research/models/parismita/tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    wave_np, sr = sf.read(str(WAV), dtype="float32")
    wave = torch.from_numpy(wave_np)
    variants = logmel_variants(wave, fb, window)
    for name, mel in variants.items():
        with torch.no_grad():
            enc = encoder_forward(sd_enc, mel)
            logits = enc @ ctc_w.T + ctc_b
        hindi = logits[:, 1536:1792]
        masked = torch.cat([hindi, logits[:, 5632:5633]], dim=-1)
        ids = masked.argmax(-1).tolist()
        nonblank = sum(1 for i in ids if i != 256)
        pieces, prev = [], None
        for i in ids:
            if i != prev and i != 256:
                pieces.append(tokens[1536 + i])
            prev = i
        text = "".join(pieces).replace("▁", " ").strip()
        print(f"{name:28s} Tmel={mel.shape[1]} nonblank={nonblank:3d} text={text[:70]!r}", flush=True)
        del enc, logits
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
