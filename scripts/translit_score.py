#!/usr/bin/env python3
"""Approximate fair scoring for romanized-output models (Swift/Apex).

Transliterates Devanagari refs to Latin with a naive scheme (inherent 'a',
no schwa deletion) and scores Latin hyps against them. Scheme mismatch vs
natural romanization inflates WER; CER is indicative only. NOT comparable
to Devanagari-native numbers -- labelled APPROXIMATE wherever used.

Usage: python scripts/translit_score.py results/swift_mucs20.json results/mucs_refs.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.wer import corpus_cer, corpus_wer

VOW = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
       "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ॐ": "om"}
CONS = {"क": "ka", "ख": "kha", "ग": "ga", "घ": "gha", "ङ": "nga", "च": "cha",
        "छ": "chha", "ज": "ja", "झ": "jha", "ञ": "nya", "ट": "ta", "ठ": "tha",
        "ड": "da", "ढ": "dha", "ण": "na", "त": "ta", "थ": "tha", "द": "da",
        "ध": "dha", "न": "na", "प": "pa", "फ": "pha", "ब": "ba", "भ": "bha",
        "म": "ma", "य": "ya", "र": "ra", "ल": "la", "व": "va", "श": "sha",
        "ष": "sha", "स": "sa", "ह": "ha", "ड़": "da", "ढ़": "dha", "फ़": "fa",
        "ज़": "za", "क़": "qa", "ख़": "kha", "ग़": "ga"}
MATRAS = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
          "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o", "ॄ": "ri"}


def translit(text: str) -> str:
    out = []
    i = 0
    chars = list(text)
    while i < len(chars):
        ch = chars[i]
        if ch in VOW:
            out.append(VOW[ch]); i += 1
        elif ch in CONS:
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            if nxt == "्":  # halant: drop inherent a, consonant cluster
                out.append(CONS[ch][:-1] if CONS[ch].endswith("a") else CONS[ch]); i += 2
            elif nxt in MATRAS:
                out.append((CONS[ch][:-1] if CONS[ch].endswith("a") else CONS[ch]) + MATRAS[nxt]); i += 2
            else:
                out.append(CONS[ch]); i += 1
        elif ch == "ं" or ch == "ँ":
            out.append("n"); i += 1
        elif ch == "ः":
            out.append("h"); i += 1
        elif ch == "़":  # nukta alone
            i += 1
        elif ch == "।" or ch == "॥":
            out.append(" "); i += 1
        else:
            out.append(ch); i += 1
    return "".join(out)


def main() -> int:
    hyp_file, refs_file = sys.argv[1], sys.argv[2]
    hyps = json.loads(Path(hyp_file).read_text(encoding="utf-8"))
    refs_raw = json.loads(Path(refs_file).read_text(encoding="utf-8"))
    refs = {r["id"]: r["text"] for r in refs_raw} if isinstance(refs_raw, list) else refs_raw
    rl, hl = [], []
    for row in hyps["rows"]:
        rl.append(translit(refs[row["id"]]))
        hl.append(row["hyp"])
    print(f"{hyp_file}: translit-ref WER={corpus_wer(rl, hl):.4f} CER={corpus_cer(rl, hl):.4f} (APPROXIMATE, scheme-limited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
