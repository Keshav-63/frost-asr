"""Synthetic tests for LM, hotword tokenization, CTC forward scoring."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.decode.ctc_ws import ctc_forward_logprob, greedy_word_spans, spot_hotwords
from frost.decode.hotwords import hotword_paths, tokenize_variant
from frost.decode.lm import NGramLM


class TestLM(unittest.TestCase):
    def test_bigram_preference(self):
        lm = NGramLM.build(["the cat sat", "the cat ran", "the dog sat", "a cat sat"])
        self.assertGreater(lm.logprob("cat", ("the",)), lm.logprob("dog", ("the",)))
        self.assertGreater(lm.logprob("sat", ("cat",)), lm.logprob("ran", ("cat",)))

    def test_unknown_word_low(self):
        lm = NGramLM.build(["hello world"])
        self.assertLess(lm.logprob("zzzqqq", ("hello",)), lm.logprob("world", ("hello",)))


class TestTokenize(unittest.TestCase):
    def test_greedy_longest_match(self):
        toks = ["▁l", "ed", "▁led", "<blk>"]
        t2i = {t: i for i, t in enumerate(toks)}
        self.assertEqual(tokenize_variant("LED", toks, t2i), [2])  # ▁led whole
        toks2 = ["▁l", "ed", "<blk>"]
        t2i2 = {t: i for i, t in enumerate(toks2)}
        self.assertEqual(tokenize_variant("LED", toks2, t2i2), [0, 1])  # ▁l + ed

    def test_missing_piece_returns_none(self):
        toks = ["▁a", "<blk>"]
        t2i = {t: i for i, t in enumerate(toks)}
        self.assertIsNone(tokenize_variant("LED", toks, t2i))


def frames_from_probs(rows):
    return np.log(np.array(rows, dtype=np.float64))


class TestCtcForwardAndSpot(unittest.TestCase):
    def test_forward_prefers_matching_sequence(self):
        # 3 frames favoring token0, blank, token0
        logp = frames_from_probs([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9], [0.9, 0.05, 0.05]])
        self.assertGreater(ctc_forward_logprob(logp, [0], 2),
                           ctc_forward_logprob(logp, [1], 2))

    def test_spot_accepts_with_boost_rejects_without(self):
        toks = ["▁led", "ity", "<blk>"]
        # greedy word "ity" (token1) over 2 frames; hotword token0 close behind
        logp = frames_from_probs([[0.4, 0.5, 0.1], [0.4, 0.5, 0.1]])
        words = [{"text": "ity", "f0": 0, "f1": 2, "token_ids": [1]}]
        paths = [{"canonical": "LED", "variant": "LED", "path": [0]}]
        texts, acc = spot_hotwords(logp, words, paths, 2, boost=0.0, margin=0.0)
        self.assertEqual(texts, ["ity"])
        self.assertEqual(acc, [])
        texts2, acc2 = spot_hotwords(logp, words, paths, 2, boost=1.0, margin=0.0)
        self.assertEqual(texts2, ["LED"])
        self.assertEqual(len(acc2), 1)

    def test_greedy_word_spans(self):
        toks = ["▁a", "b", "▁c", "<blk>"]
        words = greedy_word_spans([0, 1, 3, 2, 3], toks, 3)
        self.assertEqual([w["text"] for w in words], ["ab", "c"])
        self.assertEqual(words[0]["token_ids"], [0, 1])


if __name__ == "__main__":
    unittest.main()
