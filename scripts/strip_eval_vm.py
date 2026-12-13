#!/usr/bin/env python3
"""Recompute WER with leading 'hi>' lang token stripped (VM refs)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.wer import corpus_wer

BENCHES = [
    ("results/henil_mucs20.json", "/home/keshav/stt-research/data/bench/mucs_refs.json"),
    ("results/henil_smokehi20.json", "/home/keshav/stt-research/data/smoke/hi_refs.json"),
]
root = Path.home() / "frost-asr"
for bench_rel, refs_path in BENCHES:
    d = json.loads((root / bench_rel).read_text(encoding="utf-8"))
    refs = {r["id"]: r["text"] for r in json.loads(Path(refs_path).read_text(encoding="utf-8"))}
    raw = [r["hyp"] for r in d["rows"]]
    stripped = [h[3:].strip() if h.startswith("hi>") else h for h in raw]
    rl = [refs[r["id"]] for r in d["rows"]]
    print(f"{bench_rel}: raw_wer={corpus_wer(rl, raw):.4f} stripped_wer={corpus_wer(rl, stripped):.4f}")
