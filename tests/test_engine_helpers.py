"""Unit tests for engine helpers (pure, no sherpa/numpy)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frost.engine import adaptive_step_s


class TestAdaptiveStep(unittest.TestCase):
    def test_no_decode_yet_uses_base(self):
        self.assertEqual(adaptive_step_s(2.0, 0.0), 2.0)

    def test_stretches_above_decode_cost(self):
        # 10s decode on a growing buffer -> step must exceed decode time
        self.assertAlmostEqual(adaptive_step_s(2.0, 10.0), 11.0)

    def test_clamped_to_max(self):
        self.assertEqual(adaptive_step_s(2.0, 100.0), 20.0)
        self.assertEqual(adaptive_step_s(2.0, 100.0, max_step_s=5.0), 5.0)

    def test_fast_decode_keeps_base(self):
        self.assertEqual(adaptive_step_s(2.0, 0.5), 2.0)


if __name__ == "__main__":
    unittest.main()
