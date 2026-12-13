#!/usr/bin/env python3
"""Print Whisper encoder layer structure/signatures from transformers (VM diag)."""
import inspect

import torch
from transformers import AutoModelForSpeechSeq2Seq

torch.set_num_threads(1)
m = AutoModelForSpeechSeq2Seq.from_pretrained(
    "openai/whisper-tiny", dtype=torch.float32, low_cpu_mem_usage=True, use_kernels=False)
core = m.model
enc = core.encoder
print("ENCODER:", type(enc))
print("encoder children:", [n for n, _ in enc.named_children()])
layer = enc.layers[0]
print("\nLAYER0:", type(layer))
print(layer)
attn = layer.self_attn
print("\nATTN:", type(attn))
print("attn children:", [n for n, _ in attn.named_children()])
print("attn forward sig:", inspect.signature(attn.forward))
print("\nMLP:", type(layer.mlp))
print(layer.mlp)
for name in ("layer_norm1", "layer_norm2"):
    mod = getattr(layer, name, None)
    print(name, type(mod).__name__ if mod is not None else None)
print("\nENC forward sig:", inspect.signature(enc.forward))
print("embed module:", type(getattr(enc, 'embed_positions', None)))
conv = getattr(enc, "conv1", None)
print("conv1:", conv)
