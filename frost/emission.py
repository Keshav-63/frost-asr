"""Evidence-gated emission: provisional vs immutable committed text.

Pure-stdlib logic shared by all engine modes. A word is committed only
when (a) it lies in the agreed prefix of consecutive hypotheses and
(b) it is not inside the held-back tail (`hold_words`). Committed words
never change for the lifetime of a session; if a later hypothesis
diverges inside the committed prefix, the committed text is kept and the
full hypothesis is surfaced as provisional (visible revision, never a
silent rewrite).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

_PUNCT = ".,;:!?%\"'()[]{}<>«»“”‘’"


def _key(tok: str) -> str:
    """Comparison key: NFKC + casefold + strip edge punctuation.

    All gate comparisons (prefix agreement, exact-prefix, alignment) run on
    keys, so `gardening.` == `gardening` and `The` == `the` -- punctuation/
    case flips inside the committed prefix no longer stall commits or flip
    provisionals to full-hypothesis mode (swarm gate audit P0-1). Display
    tokens remain the original hyp words. Internal apostrophes kept.
    """
    t = unicodedata.normalize("NFKC", tok).casefold().strip(_PUNCT)
    return t if t else tok.casefold()


def _align_suffix_end(committed_keys: list[str], hyp_keys: list[str]) -> int | None:
    """Hyp index just past the committed suffix if it aligns contiguously.

    Finds a matching block ending exactly at committed's end (allowing
    interior spelling edits). Returns hyp index j+n, or None. Inputs are
    comparison keys (see _key), not display tokens.
    """
    if not committed_keys:
        return 0
    sm = SequenceMatcher(None, committed_keys, hyp_keys, autojunk=False)
    blocks = [(i, j, n) for i, j, n in sm.get_matching_blocks() if n > 0]
    total_matched = sum(n for _, _, n in blocks)
    # Require near-total alignment plus a block ending exactly at the
    # committed suffix. Tolerance scales: max(1, len//8) flipped words.
    if total_matched < len(committed_keys) - max(1, len(committed_keys) // 8):
        return None
    for i, j, n in blocks:
        if i + n == len(committed_keys):
            return j + n
    return None


def _common_prefix(a: list[str], b: list[str]) -> int:
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


@dataclass(frozen=True)
class GateUpdate:
    new_committed_text: str  # delta committed by this update (may be "")
    committed_text: str  # full committed prefix
    provisional_text: str  # uncommitted tail of current hypothesis


class EvidenceGate:
    """Commit words only from agreed prefixes, minus a held-back tail."""

    def __init__(self, hold_words: int = 2, min_agree_words: int = 3) -> None:
        if hold_words < 0 or min_agree_words < 1:
            raise ValueError("hold_words must be >= 0 and min_agree_words >= 1")
        self.hold_words = hold_words
        self.min_agree_words = min_agree_words
        self._committed: list[str] = []     # display tokens, immutable once set
        self._prev_keys: list[str] = []     # comparison keys of previous hyp

    @property
    def committed_text(self) -> str:
        return " ".join(self._committed)

    def update(self, hyp_text: str) -> GateUpdate:
        words = hyp_text.split()
        if not words:
            return GateUpdate("", self.committed_text, "")  # never poison prev on empty hyp
        wkeys = [_key(w) for w in words]
        agree = _common_prefix(wkeys, self._prev_keys)
        self._prev_keys = wkeys
        delta = ""
        committed_keys = [_key(w) for w in self._committed]
        exact = wkeys[:len(self._committed)] == committed_keys
        h_end = None if (exact or not self._committed) else _align_suffix_end(committed_keys, wkeys)
        # Provisional tail anchor: set whenever alignment succeeds, even if
        # this update commits nothing (else provisional degenerates to the
        # full hyp on every divergence -- swarm gate audit P0-2).
        align_end = h_end
        # Require a minimum agreed prefix: short fragment hypotheses can
        # spuriously agree on a word or two and must never commit.
        if agree >= max(len(self._committed), self.min_agree_words):
            commit_upto = max(len(self._committed), min(agree, len(words) - self.hold_words))
            # NEVER rewrite the committed prefix. Two extension paths:
            # (a) exact prefix match (on keys); (b) alignment: hyp diverges
            # inside the committed region (spelling flip) but its suffix
            # aligns with committed's end -- append only NEW tail words,
            # keeping committed words byte-identical.
            if commit_upto > len(self._committed) and exact:
                delta_words = words[len(self._committed):commit_upto]
                self._committed = words[:commit_upto]
                delta = " ".join(delta_words)
                align_end = commit_upto
            elif self._committed and h_end is not None:
                ext = max(0, commit_upto - h_end)  # hyp-coordinate count (ins/del-safe)
                new_words = words[h_end:h_end + ext]
                if new_words:
                    self._committed = self._committed + new_words
                    delta = " ".join(new_words)
                    align_end = h_end + len(new_words)
        if align_end is not None:
            provisional = " ".join(words[align_end:])
        elif exact:
            provisional = " ".join(words[len(self._committed):])
        else:
            provisional = hyp_text.strip()  # genuine divergence: surface full hyp
        return GateUpdate(delta, self.committed_text, provisional)

    def finalize(self, hyp_text: str) -> GateUpdate:
        """Commit the remaining tail if the final hypothesis extends the
        committed prefix; on divergence keep committed text untouched and
        surface the full final hypothesis as provisional."""
        words = hyp_text.split()
        wkeys = [_key(w) for w in words]
        self._prev_keys = wkeys
        committed_keys = [_key(w) for w in self._committed]
        if wkeys[:len(self._committed)] == committed_keys:
            delta_words = words[len(self._committed):]
            self._committed = self._committed + delta_words
            return GateUpdate(" ".join(delta_words), self.committed_text, "")
        h_end = _align_suffix_end(committed_keys, wkeys)
        if h_end is not None and h_end < len(words):
            delta_words = words[h_end:]
            self._committed = self._committed + delta_words
            return GateUpdate(" ".join(delta_words), self.committed_text, "")
        return GateUpdate("", self.committed_text, hyp_text.strip())
