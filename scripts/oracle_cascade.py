#!/usr/bin/env python3
"""Oracle headroom test for draft+verifier cascade (per-utterance selection).

Draft: Henil transducer hyps (results/henil_mucs20.json, hi> stripped).
Verifier: IndicConformer offline hyps (results/indic_arms_mucs20_t1.json).
Oracle: per utterance pick hyp with lower WER (uses refs -- upper bound only).
If oracle << min(draft, verifier), a selector might help; otherwise cascade is dead.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.wer import corpus_wer, wer

root = Path(__file__).resolve().parents[1]
indic = json.loads((root / "results/indic_arms_mucs20_t1.json").read_text(encoding="utf-8"))
henil = json.loads((root / "results/henil_mucs20.json").read_text(encoding="utf-8"))
henil_by_id = {r["id"]: r["hyp"] for r in henil["rows"]}

refs, draft, verif, oracle = [], [], [], []
wins = {"draft": 0, "verif": 0, "tie": 0}
for row in indic["rows"]:
    i = row["id"]
    if i not in henil_by_id:
        continue
    ref = row["ref"]
    d = henil_by_id[i]
    if d.startswith("hi>"):
        d = d[3:].strip()
    v = row["offline"]["hyp"]
    wd, wv = wer(ref, d), wer(ref, v)
    refs.append(ref)
    draft.append(d)
    verif.append(v)
    oracle.append(d if wd <= wv else v)
    if wd < wv:
        wins["draft"] += 1
    elif wv < wd:
        wins["verif"] += 1
    else:
        wins["tie"] += 1

print(f"n={len(refs)}")
print(f"draft-only   WER={corpus_wer(refs, draft):.4f}")
print(f"verifier-only WER={corpus_wer(refs, verif):.4f}")
print(f"oracle-select WER={corpus_wer(refs, oracle):.4f}")
print(f"per-utt wins: {wins}")
