"""Dependency-free WER/CER.

Normaliser: NFKC, lowercase, punctuation/symbols to space — but Unicode
combining marks (category M*, e.g. Devanagari matras/virama) are KEPT.
The prior session's ``smoke_sherpa_offline.normalize`` used ``[^\\w\\s]``,
which silently strips combining marks (`हिंदी` -> `ह द`); historical
REPORT_V18/RUNBOOK numbers therefore used that older convention and are
not bit-comparable with numbers from this module. Corpus WER sums
per-utterance edits.
"""

from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    kept = [
        ch if (ch.isspace() or unicodedata.category(ch)[0] in "LMN") else " "
        for ch in text
    ]
    return re.sub(r"\s+", " ", "".join(kept)).strip()


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over token sequences (DP, O(len(ref)*len(hyp)))."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str, *, normalized: bool = True) -> float:
    """Utterance WER. Returns 0.0 for empty ref+hyp, 1.0 for empty ref only."""
    if normalized:
        ref, hyp = normalize(ref), normalize(hyp)
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    return _edit_distance(r, h) / len(r)


def cer(ref: str, hyp: str, *, normalized: bool = True) -> float:
    """Utterance CER over characters of the (optionally normalised) text."""
    if normalized:
        ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(list(ref), list(hyp)) / len(ref)


def corpus_wer(refs: list[str], hyps: list[str]) -> float:
    """Corpus WER = total word edits / total ref words (jiwer-compatible)."""
    if len(refs) != len(hyps):
        raise ValueError("refs/hyps length mismatch")
    edits = words = 0
    for r, h in zip(refs, hyps):
        rt, ht = normalize(r).split(), normalize(h).split()
        edits += _edit_distance(rt, ht)
        words += len(rt)
    return edits / words if words else 0.0


def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    """Corpus CER = total char edits / total ref chars."""
    if len(refs) != len(hyps):
        raise ValueError("refs/hyps length mismatch")
    edits = chars = 0
    for r, h in zip(refs, hyps):
        rt, ht = normalize(r), normalize(h)
        edits += _edit_distance(list(rt), list(ht))
        chars += len(rt)
    return edits / chars if chars else 0.0
