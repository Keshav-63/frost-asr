"""Pure numerical tests for experiments/exp21_lineage_probe.py (no model I/O)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.exp21_lineage_probe import (  # noqa: E402
    AlignmentStats,
    _node_weight_key,
    cosine_similarity,
    linear_cka,
    orthogonal_procrustes,
)


class TestLineageMath(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2106)

    def test_cosine_known_values_and_shape(self):
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([2.0, 0.0])), 1.0)
        self.assertAlmostEqual(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 3.0])), 0.0)
        self.assertAlmostEqual(cosine_similarity(np.ones((2, 2)), -np.ones((2, 2))), -1.0)
        with self.assertRaises(ValueError):
            cosine_similarity(np.zeros(2), np.ones(2))
        with self.assertRaises(ValueError):
            cosine_similarity(np.ones(2), np.ones(3))

    def test_cka_identity_rotation_scale_and_offset(self):
        x = self.rng.normal(size=(40, 6))
        q, _ = np.linalg.qr(self.rng.normal(size=(6, 6)))
        y = 3.5 * (x @ q) + np.linspace(-2.0, 2.0, 6)
        self.assertAlmostEqual(linear_cka(x, x), 1.0, places=12)
        self.assertAlmostEqual(linear_cka(x, y), 1.0, places=12)

    def test_cka_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            linear_cka(np.ones((4, 2)), self.rng.normal(size=(4, 2)))
        with self.assertRaises(ValueError):
            linear_cka(np.ones((4, 2)), np.ones((5, 2)))

    def test_procrustes_exact_rotation_and_permutation(self):
        x = self.rng.normal(size=(50, 5))
        q, _ = np.linalg.qr(self.rng.normal(size=(5, 5)))
        y = x @ q
        residual, fitted = orthogonal_procrustes(x, y)
        self.assertAlmostEqual(residual, 0.0, places=12)
        np.testing.assert_allclose(fitted, q, atol=1e-11, rtol=1e-11)
        perm = np.eye(5)[[3, 1, 4, 0, 2]]
        residual, fitted = orthogonal_procrustes(x, x @ perm)
        self.assertAlmostEqual(residual, 0.0, places=12)
        np.testing.assert_allclose(fitted, perm, atol=1e-11, rtol=1e-11)

    def test_procrustes_residual_matches_direct_objective(self):
        x = self.rng.normal(size=(30, 4))
        y = self.rng.normal(size=(30, 4))
        residual, q = orthogonal_procrustes(x, y)
        direct = np.sum((x @ q - y) ** 2) / np.sum(y ** 2)
        self.assertAlmostEqual(residual, float(direct), places=11)
        np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-12, rtol=1e-12)

    def test_onnx_layer_dot_names_map_to_state_dict_keys(self):
        self.assertEqual(_node_weight_key("/layers.0/self_attn/linear_q/MatMul_quant"),
                         "encoder.layers.0.self_attn.linear_q.weight")
        self.assertEqual(_node_weight_key("/layers.23/feed_forward2/linear2/MatMul_quant"),
                         "encoder.layers.23.feed_forward2.linear2.weight")
        self.assertEqual(_node_weight_key("/layers.6/conv/depthwise_conv/Conv_quant"),
                         "encoder.layers.6.conv.depthwise_conv.weight")
        self.assertEqual(_node_weight_key("/pre_encode/out/MatMul_quant"), "encoder.pre_encode.out.weight")

    def test_streaming_stats_match_batch_math(self):
        x = self.rng.normal(size=(35, 4))
        y = self.rng.normal(size=(35, 4))
        stats = AlignmentStats(4)
        for start in range(0, 35, 7):
            stop = min(start + 7, 35)
            stats.update(x[start:stop], y[start:stop])
        self.assertEqual(stats.n, 35)
        self.assertAlmostEqual(stats.linear_cka(), linear_cka(x, y), places=11)
        expected, _ = orthogonal_procrustes(x, y)
        self.assertAlmostEqual(stats.procrustes_residual_mse(), expected, places=11)


if __name__ == "__main__":
    unittest.main()
