"""Stdlib-unittest tests for frost core (no third-party deps required)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frost.types import StreamMetrics, TemporalOpContract, TokenEvent
from frost.wer import cer, corpus_cer, corpus_wer, normalize, wer


class TestWer(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(wer("hello world", "Hello, world!"), 0.0)

    def test_substitution(self):
        self.assertAlmostEqual(wer("a b c", "a x c"), 1 / 3)

    def test_deletion_and_insertion(self):
        self.assertAlmostEqual(wer("a b c", "a c"), 1 / 3)
        self.assertAlmostEqual(wer("a c", "a b c"), 0.5)

    def test_empty_ref(self):
        self.assertEqual(wer("", ""), 0.0)
        self.assertEqual(wer("", "x"), 1.0)

    def test_corpus(self):
        # 1 word edit over 3 reference words total
        self.assertAlmostEqual(corpus_wer(["a b", "c"], ["a b", "x"]), 1 / 3)

    def test_cer(self):
        self.assertEqual(cer("abc", "abc"), 0.0)
        self.assertAlmostEqual(cer("abc", "axc"), 1 / 3)
        self.assertAlmostEqual(corpus_cer(["ab", "cd"], ["ab", "ce"]), 0.25)

    def test_normalize_devanagari_kept(self):
        self.assertIn("हिंदी", normalize("हिंदी!"))


class TestTypes(unittest.TestCase):
    def test_exact_requires_no_plugin(self):
        with self.assertRaises(ValueError):
            TemporalOpContract(node_id="n", op_type="custom", exact_incremental=True, plugin_required=True)

    def test_negative_right_context_rejected(self):
        with self.assertRaises(ValueError):
            TemporalOpContract(node_id="n", op_type="conv", right_context=-1)

    def test_token_event_stability(self):
        with self.assertRaises(ValueError):
            TokenEvent(token_id=1, text="x", emit_time_s=0.0, stability="final")

    def test_rtf(self):
        m = StreamMetrics(audio_duration_s=10.0, compute_time_s=2.5)
        self.assertEqual(m.rtf, 0.25)
        self.assertIsNone(StreamMetrics().rtf)


if __name__ == "__main__":
    unittest.main()
