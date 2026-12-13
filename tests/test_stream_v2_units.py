"""Pure-logic tests: logit fusion (F0/F1), frontier controller, emitter."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.stream.emitter import Emitter
from frost.stream.frontier import FrontierConfig, FrontierController
from frost.windows.fuse import LogitFuser, edge_weight


def logp_row(probs):
    p = np.array(probs, dtype=np.float64)
    return np.log(p / p.sum())


class TestFuse(unittest.TestCase):
    def test_edge_weight_ramp(self):
        self.assertEqual(edge_weight(0, 16, 32), 0.0)
        self.assertEqual(edge_weight(15, 16, 32), 0.0)
        self.assertAlmostEqual(edge_weight(24, 16, 32), 0.5)
        self.assertEqual(edge_weight(32, 16, 32), 1.0)
        self.assertEqual(edge_weight(100, 16, 32), 1.0)

    def test_f0_drops_edges_and_newest_centre_wins(self):
        f = LogitFuser(blank_id=2, vocab_size=3, method="F0", drop_frames=16, full_frames=32)
        w1 = np.tile(logp_row([0.8, 0.1, 0.1]), (100, 1))
        w2 = np.tile(logp_row([0.1, 0.8, 0.1]), (100, 1))
        f.add_window(w1, 0)
        f.add_window(w2, 50)
        fused = f.assemble(0, 150)
        # frame 10: w1 start_frame==0 is a true stream start (left edge exempt),
        # so w1's row stands (token0 dominant) instead of blank-fill.
        self.assertGreater(float(fused[10, 0]), float(fused[10, 1]))
        # frame 60: w1 local60 (centre, kept), w2 local10 (edge dropped) -> w1 wins
        self.assertGreater(float(fused[60, 0]), float(fused[60, 1]))
        # frame 90: w2 local40 centre -> overwrites to token1
        self.assertGreater(float(fused[90, 1]), float(fused[90, 0]))

    def test_f1_prob_mean(self):
        f = LogitFuser(blank_id=2, vocab_size=3, method="F1", drop_frames=0, full_frames=1)
        f.add_window(np.tile(logp_row([0.9, 0.05, 0.05]), (10, 1)), 0)
        f.add_window(np.tile(logp_row([0.1, 0.85, 0.05]), (10, 1)), 0)
        fused = f.assemble(0, 10)
        # mean probs: tok0 (0.9+0.1)/2=0.5, tok1 (0.05+0.85)/2=0.45 -> tok0 wins
        self.assertGreater(float(fused[0, 0]), float(fused[0, 1]))


class TestFrontier(unittest.TestCase):
    def _words(self, texts, ends):
        out, start = [], 0
        for t, e in zip(texts, ends):
            out.append({"text": t, "f0": start, "f1": e})
            start = e
        return out

    def test_right_guard_and_agreement(self):
        c = FrontierController(FrontierConfig(r_min_frames=16, agree_k=2, force_after_s=60.0))
        words = self._words(["a", "b", "c"], [10, 20, 30])
        c.observe(words)
        f1, _ = c.frontier_for(100, words, [], now_audio_s=6.25, frame_s=0.08)
        self.assertEqual(f1, 0)  # only seen once: no agreement beyond frontier
        c.observe(words)
        f2, _ = c.frontier_for(100, words, [], now_audio_s=6.25, frame_s=0.08)
        self.assertEqual(f2, 30)  # agreed end <= 100-16

    def test_pause_accelerator(self):
        c = FrontierController(FrontierConfig(r_min_frames=16, pause_blank_frames=6,
                                              pause_right_frames=4))
        words = self._words(["a"], [10])
        f, _ = c.frontier_for(40, words, [(10, 20)], now_audio_s=1.0, frame_s=0.08)
        self.assertGreaterEqual(f, 10)

    def test_forced_commit_logged(self):
        c = FrontierController(FrontierConfig(r_min_frames=16, r_force_frames=50,
                                              force_after_s=6.0))
        c.last_commit_audio_s = 0.0
        f, forced = c.frontier_for(200, [], [], now_audio_s=10.0, frame_s=0.08)
        self.assertTrue(forced)
        self.assertEqual(f, 150)
        c.note_commit(f, 10.0, forced)
        self.assertEqual(c.forced_count, 1)
        self.assertEqual(c.frontier, 150)


class TestEmitter(unittest.TestCase):
    def test_committed_append_only(self):
        e = Emitter()
        ev1 = e.committed(["hello"], 0.0, 0.5, 1.0)
        ev2 = e.committed(["world"], 0.5, 1.0, 2.0)
        self.assertEqual(e.committed_text, "hello world")
        self.assertEqual(ev1.text, "hello")
        self.assertEqual(ev2.text, " world")
        self.assertEqual(ev1.stability, "committed")

    def test_provisional_ghost(self):
        e = Emitter()
        ev = e.provisional("partial", 0.0, 1.0, 1.5, ghost=True)
        self.assertEqual(ev.token_id, "ghost")
        self.assertEqual(ev.stability, "provisional")
        self.assertEqual(e.committed_text, "")


if __name__ == "__main__":
    unittest.main()
