"""Pure tests for the evidence gate (no sherpa/numpy needed)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frost.emission import EvidenceGate


class TestEvidenceGate(unittest.TestCase):
    def test_commit_requires_agreement_and_holdback(self):
        g = EvidenceGate(hold_words=2)
        u1 = g.update("hello world this is")
        self.assertEqual(u1.new_committed_text, "")  # no agreement yet
        u2 = g.update("hello world this is a test")
        # agreement = 4 words; commit_upto = min(agree, len-hold) = min(4, 4) = 4
        self.assertEqual(u2.new_committed_text, "hello world this is")
        self.assertEqual(u2.committed_text, "hello world this is")
        self.assertEqual(u2.provisional_text, "a test")

    def test_committed_never_shrinks_on_divergence(self):
        g = EvidenceGate(hold_words=0)
        g.update("a b c")
        g.update("a b c d")  # commits a b c
        self.assertEqual(g.committed_text, "a b c")
        u = g.update("a x y z")  # diverges inside committed prefix
        self.assertEqual(g.committed_text, "a b c")  # unchanged
        self.assertEqual(u.new_committed_text, "")
        self.assertEqual(u.provisional_text, "a x y z")  # surfaced, not hidden

    def test_finalize_commits_tail(self):
        g = EvidenceGate(hold_words=2)
        g.update("one two three")
        u = g.finalize("one two three four")
        self.assertEqual(u.committed_text, "one two three four")
        self.assertEqual(u.new_committed_text, "one two three four")

    def test_single_word_agreement_never_commits(self):
        g = EvidenceGate(hold_words=0)
        g.update("garbage one two")
        u = g.update("garbage three four five")
        self.assertEqual(u.new_committed_text, "")
        self.assertEqual(g.committed_text, "")

    def test_finalize_divergence_keeps_committed(self):
        g = EvidenceGate(hold_words=0)
        g.update("a b c d")
        g.update("a b c d e")  # commits a b c d (agree=4)
        self.assertEqual(g.committed_text, "a b c d")
        u = g.finalize("x y z")
        self.assertEqual(u.new_committed_text, "")
        self.assertEqual(g.committed_text, "a b c d")
        self.assertEqual(u.provisional_text, "x y z")

    def test_divergent_agreement_never_rewrites_committed(self):
        g = EvidenceGate(hold_words=0)
        g.update("a b c d")
        g.update("a b c d e")  # commits "a b c d"
        self.assertEqual(g.committed_text, "a b c d")
        g.update("a b X d e f")  # diverges inside committed prefix
        u = g.update("a b X d e f g")  # agrees with the divergent hyp
        # Committed prefix is NEVER rewritten ("a b c d" intact); the
        # alignment path may only APPEND new tail words after it.
        self.assertTrue(g.committed_text.startswith("a b c d"))
        self.assertEqual(u.new_committed_text, "e f")
        self.assertEqual(g.committed_text, "a b c d e f")

    def test_alignment_extension_after_spelling_flip(self):
        g = EvidenceGate(hold_words=0)
        g.update("a b c d")
        g.update("a b c d e")  # commits "a b c d"
        self.assertEqual(g.committed_text, "a b c d")
        g.update("a b X d e f")  # diverges at third word: no commit yet
        u = g.update("a b X d e f g")  # agrees with divergent hyp -> align + extend
        # committed prefix byte-identical (c kept), new tail e f appended
        self.assertEqual(g.committed_text, "a b c d e f")
        self.assertEqual(u.new_committed_text, "e f")
        self.assertEqual(u.provisional_text, "g")

    def test_finalize_alignment_appends_tail(self):
        g = EvidenceGate(hold_words=0)
        g.update("a b c d")
        g.update("a b c d e")
        u = g.finalize("a b X d e f")
        self.assertEqual(g.committed_text, "a b c d e f")
        self.assertEqual(u.new_committed_text, "e f")

    def test_finalize_alignment_tolerates_punctuation_flips(self):
        # Live-English regression: committed words gained sentence-final
        # periods in an earlier hyp; final hyp lost them (2 flips in 24
        # words). Finalize must still append the tail after alignment.
        base = [f"w{i}" for i in range(24)]
        committed_words = list(base)
        committed_words[2] += "."
        committed_words[5] += "."
        g = EvidenceGate(hold_words=0)
        g.update(" ".join(committed_words))
        g.update(" ".join(committed_words + ["tailone"]))
        self.assertEqual(g.committed_text, " ".join(committed_words))
        u = g.finalize(" ".join(base + ["tailone", "tailtwo"]))
        self.assertTrue(g.committed_text.startswith("w0 w1 w2."))
        self.assertEqual(u.new_committed_text, "tailone tailtwo")

    def test_punct_flip_last_committed_token_finalize(self):
        # Gate audit case: last committed token flips "d." -> "d" in final
        # hyp. Keys make it an exact prefix; tail must append, not drop.
        g = EvidenceGate(hold_words=0)
        g.update("a b c d.")
        g.update("a b c d. e")
        self.assertEqual(g.committed_text, "a b c d.")
        u = g.finalize("a b c d e f")
        self.assertEqual(u.new_committed_text, "e f")
        self.assertEqual(g.committed_text, "a b c d. e f")

    def test_alternating_punct_flips_stay_in_tail_mode(self):
        # gardening. -> gardening flip must NOT degrade provisional to the
        # full hypothesis, and commits must keep advancing on repeats.
        g = EvidenceGate(hold_words=0)
        g.update("we love gardening. today")
        g.update("we love gardening. today and")
        self.assertEqual(g.committed_text, "we love gardening. today")
        u = g.update("we love gardening today and more")
        self.assertEqual(u.provisional_text, "more")  # tail, not full hyp
        self.assertTrue(g.committed_text.endswith("and"))

    def test_empty_hypothesis(self):
        g = EvidenceGate()
        u = g.update("")
        self.assertEqual(u.committed_text, "")
        self.assertEqual(u.provisional_text, "")


if __name__ == "__main__":
    unittest.main()
