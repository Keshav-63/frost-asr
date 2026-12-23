"""Pure NumPy tests for Step 0.4; no ONNX model, ORT, inference, or lock."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import probe_erf_alpha as probe  # noqa: E402


class TestExactDequantization(unittest.TestCase):
    def test_per_tensor_uint8_scale_and_zero_point(self):
        q = np.array([[[0, 1, 2, 126, 127, 128, 129, 254, 255]]], dtype=np.uint8)
        got = probe.dequantize(q, np.array(0.25, dtype=np.float32), np.array(127, dtype=np.uint8))
        expected = (q.astype(np.float64) - 127.0) * np.float64(np.float32(0.25))
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(got.dtype, np.float64)
        self.assertEqual(got.shape, q.shape)

    def test_per_channel_int8_parameters_broadcast_on_axis_zero(self):
        q = np.array([[[-2, -1, 0]], [[1, 2, 3]]], dtype=np.int8)
        scale = np.array([0.5, 2.0], dtype=np.float32)
        zero_point = np.array([-1, 2], dtype=np.int8)
        got = probe.dequantize(q, scale, zero_point)
        expected = np.array([[[-0.5, 0.0, 0.5]], [[-2.0, 0.0, 2.0]]], dtype=np.float64)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(
            probe.dequantize(q, scale.reshape(2, 1, 1), zero_point.reshape(2, 1, 1)), expected
        )
        with self.assertRaises(ValueError):
            probe.dequantize(q, np.array([1.0, 2.0, 3.0]), zero_point)


class TestFutureTapMetrics(unittest.TestCase):
    def test_future_energy_uses_indices_5_to_8_and_signed_asymmetry(self):
        weights = np.zeros((1, 1, 9), dtype=np.float64)
        weights[0, 0, :4] = 1.0
        weights[0, 0, 4] = 2.0
        weights[0, 0, 5:] = [1.0, 2.0, 3.0, 4.0]
        got = probe.layer_tap_metrics(weights)
        self.assertEqual(got["future_l2"], 30.0)
        self.assertEqual(got["past_l2"], 4.0)
        self.assertEqual(got["current_l2"], 4.0)
        self.assertEqual(got["total_l2"], 38.0)
        self.assertAlmostEqual(got["alpha_l"], 30.0 / 38.0)
        self.assertAlmostEqual(got["past_l2_share"], 4.0 / 38.0)
        self.assertAlmostEqual(got["current_l2_share"], 4.0 / 38.0)
        self.assertAlmostEqual(got["future_to_past_l2_ratio"], 7.5)
        self.assertAlmostEqual(got["kernel_asymmetry"]["signed_future_past"], 26.0 / 34.0)
        self.assertAlmostEqual(got["kernel_asymmetry"]["energy_centroid_offset"], 90.0 / 38.0)
        self.assertFalse(got["arm_d_selected"])

    def test_future_ranking_and_arm_d_threshold_is_strict(self):
        rows = [
            {"layer": 0, "alpha_l": 0.25, "weight_tensor": "w0"},
            {"layer": 1, "alpha_l": 0.3, "weight_tensor": "w1"},
            {"layer": 2, "alpha_l": 0.249, "weight_tensor": "w2"},
        ]
        self.assertEqual(probe.select_arm_d_layers(rows), [2])
        ranked = probe.future_ranking(rows)
        self.assertEqual([row["layer"] for row in ranked], [1, 0, 2])
        self.assertEqual([row["rank"] for row in ranked], [1, 2, 3])


class TestKurtosis(unittest.TestCase):
    def test_known_pearson_and_excess_kurtosis(self):
        got = probe.kurtosis_across_taps(np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]))
        self.assertAlmostEqual(got["pearson_pooled"], 1.7)
        self.assertAlmostEqual(got["excess_pooled"], -1.3)
        self.assertAlmostEqual(got["channel_pearson_values"][0], 1.7)
        self.assertEqual(got["zero_variance_channels"], 0)

    def test_single_nonzero_tap_and_zero_variance_channel(self):
        delta = np.zeros((2, 9), dtype=np.float64)
        delta[0, 4] = 1.0
        delta[1, :] = 2.0
        got = probe.kurtosis_across_taps(delta)
        # For one nonzero among nine values: m4/m2^2 = 57/8.
        self.assertAlmostEqual(got["channel_pearson_values"][0], 57.0 / 8.0)
        self.assertTrue(np.isnan(got["channel_pearson_values"][1]))
        self.assertEqual(got["zero_variance_channels"], 1)
        self.assertAlmostEqual(got["channel_pearson_mean"], 57.0 / 8.0)


class TestDerivedImpulseModel(unittest.TestCase):
    def test_two_layer_convolution_and_strict_future_tail(self):
        kernels = [
            np.array([[1.0, 2.0, 1.0]]),
            np.array([[1.0, 0.0, 1.0]]),
        ]
        offsets, response = probe.cascade_impulse(kernels)
        np.testing.assert_array_equal(offsets, [-2, -1, 0, 1, 2])
        np.testing.assert_array_equal(response, [[1.0, 2.0, 2.0, 2.0, 1.0]])
        got = probe.impulse_tail_metrics(offsets, response, radii=[0, 1])
        self.assertEqual(got["total_l2_energy"], 14.0)
        self.assertEqual(got["tails"][0]["future_tail_l2_energy"], 5.0)
        self.assertAlmostEqual(got["tails"][0]["future_tail_l2_share"], 5.0 / 14.0)
        self.assertEqual(got["tails"][1]["future_tail_l2_energy"], 1.0)
        self.assertEqual(got["tails"][1]["past_tail_l2_energy"], 1.0)
        self.assertEqual(got["tails"][1]["two_sided_tail_l2_energy"], 2.0)
        self.assertAlmostEqual(got["tails"][1]["future_tail_l2_share"], 1.0 / 14.0)

    def test_l2_energy_profile_cascade_has_normalized_tail_mass(self):
        kernels = [
            np.array([[1.0, 2.0, 1.0]]),
            np.array([[1.0, 0.0, 1.0]]),
        ]
        offsets, mass = probe.cascade_l2_energy_profiles(kernels)
        np.testing.assert_array_equal(offsets, [-2, -1, 0, 1, 2])
        np.testing.assert_allclose(mass, np.array([1.0, 4.0, 2.0, 4.0, 1.0]) / 12.0)
        got = probe.energy_profile_tail_metrics(offsets, mass, radii=[0, 1])
        self.assertAlmostEqual(got["total_l2_energy"], 1.0)
        self.assertAlmostEqual(got["tails"][0]["future_tail_l2_energy"], 5.0 / 12.0)
        self.assertAlmostEqual(got["tails"][1]["future_tail_l2_share"], 1.0 / 12.0)
        self.assertAlmostEqual(got["tails"][1]["two_sided_tail_l2_share"], 2.0 / 12.0)

    def test_unit_l2_variant_removes_per_layer_gain(self):
        base = [np.array([[1.0, 2.0, 1.0]]), np.array([[1.0, 0.0, 1.0]])]
        scaled = [base[0] * 100.0, base[1] * 0.01]
        offsets_a, response_a = probe.cascade_impulse(base, unit_l2_per_layer=True)
        offsets_b, response_b = probe.cascade_impulse(scaled, unit_l2_per_layer=True)
        np.testing.assert_array_equal(offsets_a, offsets_b)
        np.testing.assert_allclose(response_a, response_b, rtol=0.0, atol=0.0)

    def test_zero_impulse_has_zero_energy_and_undefined_share(self):
        got = probe.impulse_tail_metrics(np.array([-1, 0, 1]), np.zeros((2, 3)), radii=[0])
        self.assertEqual(got["total_l2_energy"], 0.0)
        self.assertEqual(got["tails"][0]["future_tail_l2_energy"], 0.0)
        self.assertIsNone(got["tails"][0]["future_tail_l2_share"])


if __name__ == "__main__":
    unittest.main()
