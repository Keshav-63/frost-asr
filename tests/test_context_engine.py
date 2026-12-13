"""Pure tests for context-window CTC collapse (no torch/onnx needed)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frost.context_engine import collapse_ids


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


if __name__ == "__main__":
    unittest.main()
