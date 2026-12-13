#!/usr/bin/env python3
"""Debug manual CTC decode: argmax histogram + token mapping for one wav."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import soundfile as sf
import torch

from indic_stale import load_all
from frost.nemo_conformer import encoder_forward, mel_frontend

torch.set_num_threads(1)
fb, window, sd_enc, ctc_w, ctc_b = load_all()
tokens = [ln.split()[0] for ln in (Path.home() / "stt-research/models/parismita/tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
print("tokens len:", len(tokens))
print("tokens[1536:1544]:", tokens[1536:1544])
print("tokens[-3:]:", tokens[-3:])
wave_np, sr = sf.read(str(Path.home() / "stt-research/data/bench/mucs/598753_406yMKxIdSDHRf8H_0000.wav"), dtype="float32")
wave = torch.from_numpy(wave_np)
with torch.no_grad():
    mel = mel_frontend(wave, fb, window)
    enc = encoder_forward(sd_enc, mel)
    logits = enc @ ctc_w.T + ctc_b
hindi = logits[:, 1536:1792]
masked = torch.cat([hindi, logits[:, 5632:5633]], dim=-1)
ids = masked.argmax(-1).tolist()
print("argmax counter (top):", Counter(ids).most_common(8))
nonblank = [(i, v) for i, v in enumerate(ids) if v != 256]
print("nonblank frames:", len(nonblank), "first:", nonblank[:15])
print("decoded pieces:", [tokens[1536 + v] for _, v in nonblank[:20]])
full_ids = logits.argmax(-1).tolist()
print("full-logit argmax counter (top):", Counter(full_ids).most_common(8))
