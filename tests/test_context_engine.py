"""Pure tests for context-window CTC collapse (no torch/onnx needed)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frost.context_engine import (collapse_ids, enc_frame_s, enc_frames,
                                  samples_per_enc_frame)


def fake_tokens():
    toks = ["?"] * 5633
    toks[1536] = "<unk>"
    toks[1537] = "▁hello"
    toks[1538] = "▁world"
    toks[1539] = "▁हिंदी"
    return toks


class TestCollapse(unittest.TestCase):
    def test_blank_and_repeat_collapse(self):
        t = fake_tokens()
        # 256=blank; repeats collapse; blank separates repeats
        ids = [256, 1, 1, 256, 1, 2, 2, 256]
        self.assertEqual(collapse_ids(ids, t), "hello hello world")

    def test_word_joiner(self):
        t = fake_tokens()
        self.assertEqual(collapse_ids([1, 2], t), "hello world")

    def test_empty(self):
        self.assertEqual(collapse_ids([], fake_tokens()), "")
        self.assertEqual(collapse_ids([256, 256], fake_tokens()), "")

    def test_en_collapse(self):
        toks = ["?"] * 1025
        toks[10] = "▁hello"
        toks[11] = "▁world"
        ids = [1024, 10, 10, 1024, 10, 11, 1024]
        self.assertEqual(collapse_ids(ids, toks, offset=0, blank=1024), "hello hello world")
        self.assertEqual(collapse_ids([1024, 1024], toks, offset=0, blank=1024), "")

    def test_hindi_defaults_match_explicit(self):
        t = fake_tokens()
        ids = [256, 1, 1, 256, 1, 2, 2, 256]
        self.assertEqual(collapse_ids(ids, t),
                         collapse_ids(ids, t, offset=1536, blank=256))

    def test_grid_helpers(self):
        self.assertAlmostEqual(enc_frame_s(4), 0.04)
        self.assertAlmostEqual(enc_frame_s(8), 0.08)
        self.assertEqual(samples_per_enc_frame(4), 640)
        self.assertEqual(samples_per_enc_frame(8), 1280)
        self.assertEqual(enc_frames(2.0, 4), 50)
        self.assertEqual(enc_frames(2.0, 8), 25)
        self.assertEqual(enc_frames(4.0, 8), 50)


if __name__ == "__main__":
    unittest.main()
