#!/usr/bin/env python3
"""Print WhisperEncoderLayer.forward and WhisperEncoder.forward source."""
from pathlib import Path

import transformers.models.whisper.modeling_whisper as mw

src = Path(mw.__file__).read_text(encoding="utf-8").splitlines()


def show(cls_name: str, n: int = 45) -> None:
    for i, line in enumerate(src):
        if line.startswith(f"class {cls_name}("):
            print(f"===== {cls_name} @line {i+1} =====")
            for ln in src[i:i + n]:
                print(ln)
            print()
            return
    print(f"NOT FOUND {cls_name}")


print("===== layer forward tail (lines 394-420) =====")
for ln in src[393:420]:
    print(ln)
print("\n===== encoder forward body (from expected_seq_length) =====")
for i, line in enumerate(src):
    if "expected_seq_length" in line and "config.max_source_positions" in line:
        for ln in src[i:i + 45]:
            print(ln)
        break
