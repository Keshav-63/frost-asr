"""Synthetic-logit tests for CTC prefix beam (no torch needed)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.decode.prefix_beam import decode_prefix, prefix_beam_search

TOKENS = ["▁a", "b", "▁c", "<blk>"]
BLANK = 3


def make_logits(seq):
    """seq: list of token ids per frame (with repeats collapsed by CTC)."""
    T = len(seq)
    logp = np.full((T, 4), -9.0)
    for t, tok in enumerate(seq):
        logp[t, tok] = 0.0
        logp[t] -= np.logaddexp.reduce(logp[t])
    return logp


class TestPrefixBeam(unittest.TestCase):
    def test_simple_sequence(self):
        # frames: a b blank c -> words "ab", "c"
        logp = make_logits([0, 1, 3, 2])
        best, _ = prefix_beam_search(logp, TOKENS, BLANK, beam_width=8)
        self.assertEqual(decode_prefix(best, TOKENS), "ab c")

    def test_repeat_needs_blank(self):
        # ▁a blank ▁a -> two words "a a"; ▁a ▁a (no blank) -> one word "a"
        logp = make_logits([0, 3, 0])
        best, _ = prefix_beam_search(logp, TOKENS, BLANK, beam_width=8)
        self.assertEqual(decode_prefix(best, TOKENS), "a a")
        logp2 = make_logits([0, 0])
        best2, _ = prefix_beam_search(logp2, TOKENS, BLANK, beam_width=8)
        self.assertEqual(decode_prefix(best2, TOKENS), "a")

    def test_lm_flips_ambiguous_word(self):
        # Second word ambiguous: ▁b (0.45) vs ▁c (0.40). Plain beam picks b;
        # LM strongly prefers final word "c" -> with alpha>0 beam picks c.
        toks = ["▁a", "▁b", "▁c", "<blk>"]
        logp = np.full((3, 4), -9.0)
        logp[0] = [0.0, -9.0, -9.0, -9.0]
        logp[1] = [math.log(0.05), math.log(0.45), math.log(0.40), math.log(0.10)]
        logp[2] = [-9.0, -9.0, -9.0, 0.0]

        class FakeLM:
            def logprob(self, word, ctx):
                return -0.1 if word == "c" else -5.0

        best_plain, _ = prefix_beam_search(logp, toks, 3, beam_width=8)
        best_lm, _ = prefix_beam_search(logp, toks, 3, beam_width=8,
                                        alpha=1.0, beta=0.0, lm=FakeLM())
        self.assertEqual(decode_prefix(best_plain, toks), "a b")
        self.assertEqual(decode_prefix(best_lm, toks), "a c")


if __name__ == "__main__":
    unittest.main()
