"""Tests for v2 frontend (raw mel global frames, normalise) + window grid."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.frontend.normalise import RunningStats, normalize
from frost.frontend.raw_mel import logmel_full, logmel_slice, mel_frame_count
from frost.windows.grid import WindowGrid


class TestRawMel(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.wave = rng.standard_normal(16000 * 2).astype(np.float32) * 0.1
        self.fb = np.abs(rng.standard_normal((80, 257)))
        self.win = np.hanning(400).astype(np.float64)

    def test_full_shape(self):
        mel = logmel_full(self.wave, self.fb, self.win)
        self.assertEqual(mel.shape, (80, mel_frame_count(len(self.wave))))

    def test_slice_equals_full(self):
        full = logmel_full(self.wave, self.fb, self.win)
        for f0, f1 in [(0, 50), (10, 100), (100, 200), (0, 201)]:
            sl = logmel_slice(self.wave, 0, self.fb, self.win, f0, f1)
            np.testing.assert_allclose(sl, full[:, f0:f1], rtol=0, atol=1e-9)

    def test_slice_with_buffer_offset(self):
        # Buffer starts at global sample 15200 (frame 95 center) so frames
        # 100..150 have full left context in-buffer (session ring-buffer
        # contract); slice must equal the full-file slice.
        full = logmel_full(self.wave, self.fb, self.win)
        sl = logmel_slice(self.wave[15200:], 15200, self.fb, self.win, 100, 150)
        np.testing.assert_allclose(sl, full[:, 100:150], rtol=0, atol=1e-9)


class TestNormalise(unittest.TestCase):
    def test_n0_zero_mean(self):
        x = np.random.default_rng(1).standard_normal((80, 100)) * 3 + 5
        y, _ = normalize(x, "N0")
        np.testing.assert_allclose(y.mean(axis=1), 0, atol=1e-9)

    def test_n1_seeding_then_running(self):
        rng = np.random.default_rng(2)
        rs = RunningStats()
        y0, rs = normalize(rng.standard_normal((80, 100)) + 10, "N1", rs)
        self.assertEqual(rs.count, 100)
        big = rng.standard_normal((80, 300)) + 10
        y1, rs = normalize(big, "N1", rs)
        self.assertEqual(rs.count, 400)
        # running mean ~10 -> normalized values centered near 0
        self.assertLess(abs(float(y1.mean())), 0.2)

    def test_n2_and_bad_mode(self):
        x = np.random.default_rng(3).standard_normal((80, 250)) + 2
        y, _ = normalize(x, "N2", RunningStats())
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        with self.assertRaises(ValueError):
            normalize(x, "N9")


class TestGrid(unittest.TestCase):
    def test_alignment_validation(self):
        WindowGrid(window_s=12.0, step_s=2.0, frame_samples=1280)  # ok
        with self.assertRaises(ValueError):
            WindowGrid(window_s=12.0, step_s=1.5, frame_samples=1280)  # 24000 % 1280 != 0
        with self.assertRaises(ValueError):
            WindowGrid(window_s=12.3, step_s=2.0, frame_samples=1280)

    def test_windows_upto(self):
        g = WindowGrid(window_s=12.0, step_s=2.0, frame_samples=1280)
        fed = 16000 * 13
        self.assertEqual(g.windows_upto(fed), [(0, 192000, False)])
        fin = g.windows_upto(fed, final=True)
        self.assertEqual(fin, [(0, 192000, False), (32000, fed, True)])

    def test_start_for_never_inside_uncommitted(self):
        g = WindowGrid(window_s=12.0, step_s=2.0, frame_samples=1280)
        s = g.start_for(end_sample=300000, commit_frontier_sample=100000, l_ctx_s=3.0)
        self.assertEqual(s, 96000)  # aligned down from max(52000, 108000)
        self.assertEqual(s % g.step_samples, 0)


if __name__ == "__main__":
    unittest.main()
