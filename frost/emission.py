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

from dataclasses import dataclass
from difflib import SequenceMatcher


def _align_suffix_end(committed: list[str], words: list[str]) -> int | None:
    """Hyp index just past the committed suffix if it aligns contiguously.

    Finds a matching block ending exactly at committed's end (allowing
    interior spelling edits). Returns hyp index j+n, or None.
    """
    if not committed:
        return 0
    sm = SequenceMatcher(None, committed, words, autojunk=False)
    blocks = [(i, j, n) for i, j, n in sm.get_matching_blocks() if n > 0]
    total_matched = sum(n for _, _, n in blocks)
    # Require near-total alignment plus a block ending exactly at the
    # committed suffix. Tolerance scales: max(1, len//8) flipped words --
    # live English hyps flip punctuation tokens ("gardening." vs
    # "gardening") several times per sentence (caught in live demo:
    # finalize dropped the whole tail sentence).
    if total_matched < len(committed) - max(1, len(committed) // 8):
        return None
    for i, j, n in blocks:
        if i + n == len(committed):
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
        self._committed: list[str] = []
        self._prev_words: list[str] = []

    @property
    def committed_text(self) -> str:
        return " ".join(self._committed)

    def update(self, hyp_text: str) -> GateUpdate:
        words = hyp_text.split()
        agree = _common_prefix(words, self._prev_words)
        self._prev_words = words
        delta = ""
        align_end: int | None = None
        # Require a minimum agreed prefix: short fragment hypotheses can
        # spuriously agree on a word or two and must never commit.
        if agree >= max(len(self._committed), self.min_agree_words):
            commit_upto = max(len(self._committed), min(agree, len(words) - self.hold_words))
            # NEVER rewrite the committed prefix. Two extension paths:
            # (a) exact prefix match; (b) alignment: hyp diverges inside the
            # committed region (spelling flip) but its suffix aligns with
            # committed's end -- append only the NEW tail words, keeping
            # committed words byte-identical. Without (b) a single flipped
            # spelling stalls all future commits (caught live on long10_hi
            # and CandA engine bench: committed WER 56.6% vs direct 46.4%).
            if commit_upto > len(self._committed) and words[:len(self._committed)] == self._committed:
                delta_words = words[len(self._committed):commit_upto]
                self._committed = words[:commit_upto]
                delta = " ".join(delta_words)
                align_end = commit_upto
            elif self._committed:
                h_end = _align_suffix_end(self._committed, words)
                if h_end is not None:
                    ext = commit_upto - len(self._committed)
                    new_words = words[h_end:h_end + ext]
                    if new_words:
                        self._committed = self._committed + new_words
                        delta = " ".join(new_words)
                        align_end = h_end + len(new_words)
        if align_end is not None:
            provisional = " ".join(words[align_end:])
        elif words[:len(self._committed)] == self._committed:
            provisional = " ".join(words[len(self._committed):])
        else:
            provisional = hyp_text.strip()  # divergence: surface full hyp
        return GateUpdate(delta, self.committed_text, provisional)

    def finalize(self, hyp_text: str) -> GateUpdate:
        """Commit the remaining tail if the final hypothesis extends the
        committed prefix; on divergence keep committed text untouched and
        surface the full final hypothesis as provisional."""
        words = hyp_text.split()
        self._prev_words = words
        if words[:len(self._committed)] == self._committed:
            delta_words = words[len(self._committed):]
            self._committed = self._committed + delta_words
            return GateUpdate(" ".join(delta_words), self.committed_text, "")
        h_end = _align_suffix_end(self._committed, words)
        if h_end is not None and h_end < len(words):
            delta_words = words[h_end:]
            self._committed = self._committed + delta_words
            return GateUpdate(" ".join(delta_words), self.committed_text, "")
        return GateUpdate("", self.committed_text, hyp_text.strip())
