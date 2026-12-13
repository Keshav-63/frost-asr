#!/usr/bin/env python3
"""Print targeted sections of NeMo source (wheel extracted at /tmp/nemo_src)."""
from pathlib import Path

SRC = Path("/tmp/nemo_src")


def show(path: Path, start: int, n: int, title: str) -> None:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"\n===== {title} ({path.name}:{start + 1}) =====")
    for i in range(start, min(len(lines), start + n)):
        print(f"{i + 1:5d}: {lines[i]}")


def find(lines, needle, start=0):
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    return -1


cm = SRC / "nemo/collections/asr/parts/submodules/conformer_modules.py"
lines = cm.read_text(encoding="utf-8", errors="replace").splitlines()
i = find(lines, "class ConformerLayer")
j = find(lines, "def forward", i)
show(cm, j, 75, "ConformerLayer.forward")
k = find(lines, "class ConvModule")
j2 = find(lines, "def forward", k)
show(cm, j2, 45, "ConvModule.forward")

mha = SRC / "nemo/collections/asr/parts/submodules/multi_head_attention.py"
mlines = mha.read_text(encoding="utf-8", errors="replace").splitlines()
idxs = [i for i, ln in enumerate(mlines) if "pos_bias_u" in ln]
print("\npos_bias_u occurrences at lines:", [i + 1 for i in idxs])
for start in idxs[:3]:
    show(mha, max(0, start - 18), 55, "MHA pos_bias context")

enc = SRC / "nemo/collections/asr/modules/conformer_encoder.py"
elines = enc.read_text(encoding="utf-8", errors="replace").splitlines()
show(mha, 284, 85, "RelPos MHA forward body")

elines = enc.read_text(encoding="utf-8", errors="replace").splitlines()
ci = find(elines, "class RelPositionalEncoding")
if ci >= 0:
    show(enc, ci, 85, "RelPositionalEncoding")
else:
    print("RelPositionalEncoding class not in conformer_encoder.py")
ci2 = find(elines, "self.pos_enc(")
if ci2 >= 0:
    show(enc, ci2 - 6, 30, "pos_enc call site")

for kw in ("pos_enc", "xscale", "pre_encode ="):
    idxs = [i for i, ln in enumerate(elines) if kw in ln]
    print(f"\n{kw} occurrences:", [i + 1 for i in idxs][:8])
    for start in idxs[:2]:
        show(enc, max(0, start - 4), 22, f"encoder {kw}")
