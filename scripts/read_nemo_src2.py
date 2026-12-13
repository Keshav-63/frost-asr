#!/usr/bin/env python3
"""Focused: RelPos MHA forward body + RelPositionalEncoding class."""
from pathlib import Path

SRC = Path("/tmp/nemo_src")
mha = SRC / "nemo/collections/asr/parts/submodules/multi_head_attention.py"
lines = mha.read_text(encoding="utf-8", errors="replace").splitlines()
print("===== RelPositionMultiHeadAttention.forward (lines 285-380) =====")
for i in range(284, min(len(lines), 380)):
    print(f"{i + 1:5d}: {lines[i]}")

print("\n===== searching RelPositionalEncoding =====")
for p in SRC.rglob("*.py"):
    try:
        ls = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        continue
    for i, ln in enumerate(ls):
        if ln.startswith("class RelPositionalEncoding"):
            print(f"found in {p.relative_to(SRC)}:{i + 1}")
            for j in range(i, min(len(ls), i + 90)):
                print(f"{j + 1:5d}: {ls[j]}")
            raise SystemExit(0)
print("not found")
