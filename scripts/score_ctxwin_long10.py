#!/usr/bin/env python3
"""Score the ctxwin session demo log (long10_hi) against the reference."""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.wer import corpus_cer, corpus_wer

log = Path("results/ctxwin_long10_demo.log").read_text(encoding="utf-8")
hyp = None
for line in log.splitlines():
    if line.startswith("[demo] committed:"):
        hyp = ast.literal_eval(line.split(":", 1)[1].strip())
        break
assert hyp is not None, "committed line not found"
ref = json.loads(Path("results/vad_long10.json").read_text(encoding="utf-8"))["ref"]
print(f"wer={corpus_wer([ref], [hyp]):.4f} cer={corpus_cer([ref], [hyp]):.4f}")
print(f"ref_words={len(ref.split())} hyp_words={len(hyp.split())}")
