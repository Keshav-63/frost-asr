#!/usr/bin/env python3
"""Recompute WER from bench json rows with a leading lang-token stripped."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.wer import corpus_wer

for name in sys.argv[1:]:
    d = json.loads(Path(name).read_text(encoding="utf-8"))
    rows = d["rows"]
    # refs are not stored in transducer bench rows; refs from summary run only.
    # Rows carry hyp only -> need refs sidecar: load by matching known benches.
    print(name, "summary:", d.get("summary"))
