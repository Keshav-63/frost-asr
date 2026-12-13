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
        # Require a minimum agreed prefix: short fragment hypotheses can
        # spuriously agree on a word or two and must never commit.
        if agree >= max(len(self._committed), self.min_agree_words):
            commit_upto = max(len(self._committed), min(agree, len(words) - self.hold_words))
            # NEVER rewrite the committed prefix: extend only if the new
            # hypothesis still starts with exactly the committed words.
            # (Two successive divergent hyps can agree with each other
            # while disagreeing with committed text -- caught live on
            # long10_hi where a committed word's spelling later changed.)
            if commit_upto > len(self._committed) and words[:len(self._committed)] == self._committed:
                delta_words = words[len(self._committed):commit_upto]
                self._committed = words[:commit_upto]
                delta = " ".join(delta_words)
        if words[:len(self._committed)] == self._committed:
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
        return GateUpdate("", self.committed_text, hyp_text.strip())
