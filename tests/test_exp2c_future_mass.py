"""Pure NumPy tests for Exp 2C attention-logit math; no ONNX/ORT/model/lock."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp2c_future_mass as exp  # noqa: E402


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return -np.sum(np.where(p > 0.0, p * np.log(p), 0.0), axis=-1)


class TestExp2CFutureMassMath(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261223)
        self.logits = rng.normal(0.0, 2.0, size=(1, 3, 6))
        base_values = rng.normal(size=(1, 1, 6, 4))
        self.values = np.broadcast_to(base_values, (1, 3, 6, 4)).copy()
        self.virtual_logits = rng.normal(size=(1, 3))

    def test_virtual_slot_is_row_stochastic_and_matches_manual_formula(self):
        beta = 0.5
        result = exp.future_mass_softmax(self.logits, self.values, self.virtual_logits, beta=beta)
        p = result["probabilities"]
        self.assertEqual(p.shape, (1, 3, 7))
        np.testing.assert_allclose(p.sum(axis=-1), 1.0, rtol=0.0, atol=2e-15)
        z = np.concatenate([self.logits, (self.virtual_logits + beta)[..., None]], axis=-1)
        expected_p = exp.softmax_rows(z)
        np.testing.assert_allclose(p, expected_p, rtol=0.0, atol=0.0)
        mean_v = self.values.mean(axis=-2)
        expected_context = (np.einsum("...k,...kd->...d", expected_p[..., :-1], self.values)
                            + expected_p[..., -1, None] * mean_v)
        np.testing.assert_allclose(result["context"], expected_context, rtol=0.0, atol=2e-15)

    def test_full_future_disables_virtual_slot_with_zero_effect(self):
        result = exp.future_mass_softmax(self.logits, self.values, self.virtual_logits,
                                         beta=100.0, compensation_enabled=False)
        expected_p = exp.softmax_rows(self.logits)
        np.testing.assert_array_equal(result["probabilities"], expected_p)
        np.testing.assert_array_equal(result["real_probabilities"], expected_p)
        np.testing.assert_array_equal(result["virtual_probability"], np.zeros((1, 3)))
        np.testing.assert_allclose(result["context"], exp.attention_context(expected_p, self.values),
                                   rtol=0.0, atol=0.0)

    def test_beta_monotonically_moves_mass_to_virtual_slot(self):
        betas = (-1.0, 0.0, 0.5, 2.0)
        rows = [exp.future_mass_softmax(self.logits, self.values, self.virtual_logits, beta=b)
                for b in betas]
        pv = np.stack([r["virtual_probability"] for r in rows])
        real = np.stack([r["real_probabilities"].sum(axis=-1) for r in rows])
        self.assertTrue(np.all(np.diff(pv, axis=0) > 0.0))
        self.assertTrue(np.all(np.diff(real, axis=0) < 0.0))
        np.testing.assert_allclose(pv + real, 1.0, rtol=0.0, atol=2e-15)

    def test_virtual_slot_preserves_within_real_key_probability_ratios(self):
        lo = exp.future_mass_softmax(self.logits, self.values, self.virtual_logits, beta=-1.0)
        hi = exp.future_mass_softmax(self.logits, self.values, self.virtual_logits, beta=2.0)
        ratio_lo = lo["real_probabilities"][..., 1:] / lo["real_probabilities"][..., :-1]
        ratio_hi = hi["real_probabilities"][..., 1:] / hi["real_probabilities"][..., :-1]
        np.testing.assert_allclose(ratio_lo, ratio_hi, rtol=2e-14, atol=0.0)

    def test_virtual_content_logit_uses_mean_key_and_sqrt_dim(self):
        queries = np.array([[[1.0, 2.0], [3.0, -1.0]]])
        keys = np.array([[[2.0, 0.0], [0.0, 4.0], [4.0, 4.0], [2.0, -4.0]]])
        result = exp.mean_kv_content_logits(queries, keys)
        mean_k = keys.mean(axis=-2)
        expected = np.matmul(queries, mean_k[..., None])[..., 0] / np.sqrt(2.0)
        np.testing.assert_allclose(result, expected, rtol=0.0, atol=2e-15)
        oldest = np.matmul(queries, keys[..., :1, :].transpose(0, 2, 1))[..., 0] / np.sqrt(2.0)
        self.assertGreater(float(np.max(np.abs(result - oldest))), 1e-3)
        with self.assertRaises(ValueError):
            exp.mean_kv_content_logits(queries, np.zeros((1, 4, 3)))

    def test_virtual_value_is_exact_window_mean_not_oldest_key(self):
        result = exp.future_mass_softmax(self.logits, self.values, self.virtual_logits, beta=0.0)
        p_real = result["real_probabilities"]
        p_virt = result["virtual_probability"]
        mean_v = self.values.mean(axis=-2)
        expected = exp.attention_context(p_real, self.values) + p_virt[..., None] * mean_v
        np.testing.assert_allclose(result["context"], expected, rtol=0.0, atol=2e-15)
        oldest_instead = exp.attention_context(p_real, self.values) + p_virt[..., None] * self.values[..., 0, :]
        self.assertGreater(float(np.max(np.abs(result["context"] - oldest_instead))), 1e-3)

    def test_masked_rows_remain_finite_and_fully_masked_row_uses_only_virtual(self):
        logits = self.logits.copy()
        logits[0, 0, :2] = -np.inf
        logits[0, 1, :] = -np.inf
        result = exp.future_mass_softmax(logits, self.values, self.virtual_logits)
        np.testing.assert_allclose(result["probabilities"].sum(axis=-1), 1.0, rtol=0.0, atol=2e-15)
        np.testing.assert_array_equal(result["real_probabilities"][0, 1], np.zeros(6))
        self.assertAlmostEqual(float(result["virtual_probability"][0, 1]), 1.0, places=15)
        self.assertTrue(np.isfinite(result["context"]).all())
        disabled = exp.future_mass_softmax(logits, self.values, self.virtual_logits,
                                           compensation_enabled=False)
        np.testing.assert_array_equal(disabled["probabilities"][0, 1], np.zeros(6))

    def test_extreme_logits_are_stable(self):
        logits = np.array([[[10000.0, 9999.0, -10000.0]]])
        values = np.arange(12, dtype=np.float64).reshape(1, 1, 3, 4)
        result = exp.future_mass_softmax(logits, values, np.array([[9998.0]]), beta=1000.0)
        self.assertTrue(np.isfinite(result["probabilities"]).all())
        self.assertTrue(np.isfinite(result["context"]).all())
        np.testing.assert_allclose(result["probabilities"].sum(axis=-1), 1.0, rtol=0.0, atol=2e-15)

    def test_reference_formula_validation(self):
        with self.assertRaises(ValueError):
            exp.future_mass_softmax(self.logits, self.values[..., :2, :, :], self.virtual_logits)
        with self.assertRaises(ValueError):
            exp.future_mass_softmax(self.logits, self.values, self.virtual_logits[:, :2])
        bad = self.logits.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            exp.future_mass_softmax(bad, self.values, self.virtual_logits)
        with self.assertRaises(ValueError):
            exp.future_mass_softmax(self.logits, self.values, self.virtual_logits, beta=np.inf)
        with self.assertRaises(ValueError):
            exp.tail4_logit_penalty(self.logits, -1.0)
        with self.assertRaises(ValueError):
            exp.late_softmax_temperature(self.logits, 0.0)

    def test_tail4_zero_penalty_is_identity_and_softmax_stays_row_stochastic(self):
        adjusted = exp.tail4_logit_penalty(self.logits, 0.0)
        np.testing.assert_array_equal(adjusted, self.logits)
        for lam in (1.0, 2.0, 4.0):
            adjusted = exp.tail4_logit_penalty(self.logits, lam)
            np.testing.assert_allclose(adjusted[..., :-4], self.logits[..., :-4], rtol=0.0, atol=0.0)
            np.testing.assert_allclose(adjusted[..., -4:], self.logits[..., -4:] - lam, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(exp.softmax_rows(adjusted).sum(axis=-1), 1.0,
                                       rtol=0.0, atol=2e-15)

    def test_tail4_penalty_monotonically_reduces_tail_mass(self):
        lambdas = (0.0, 1.0, 2.0, 4.0)
        masses = []
        for lam in lambdas:
            p = exp.softmax_rows(exp.tail4_logit_penalty(self.logits, lam))
            masses.append(p[..., -4:].sum(axis=-1))
        masses = np.stack(masses)
        self.assertTrue(np.all(np.diff(masses, axis=0) <= 1e-15))
        self.assertLess(float(masses[-1].mean()), float(masses[0].mean()))

    def test_tail4_penalty_preserves_nontail_probability_ratios(self):
        p0 = exp.softmax_rows(exp.tail4_logit_penalty(self.logits, 0.0))
        p4 = exp.softmax_rows(exp.tail4_logit_penalty(self.logits, 4.0))
        np.testing.assert_allclose(p0[..., 1:2] / p0[..., 0:1], p4[..., 1:2] / p4[..., 0:1],
                                   rtol=2e-14, atol=0.0)

    def test_temperature_one_is_identity_and_larger_tau_flattens(self):
        np.testing.assert_array_equal(exp.late_softmax_temperature(self.logits, 1.0), self.logits)
        peaked = np.array([[[8.0, 0.0, -2.0]]])
        p1 = exp.softmax_rows(exp.late_softmax_temperature(peaked, 1.0))
        p2 = exp.softmax_rows(exp.late_softmax_temperature(peaked, 1.25))
        np.testing.assert_allclose(p1.sum(axis=-1), 1.0, rtol=0.0, atol=2e-15)
        np.testing.assert_allclose(p2.sum(axis=-1), 1.0, rtol=0.0, atol=2e-15)
        self.assertTrue(np.all(_entropy(p2) > _entropy(p1)))

    def test_temperature_preserves_hard_masks(self):
        logits = self.logits.copy()
        logits[..., 2] = -np.inf
        adjusted = exp.late_softmax_temperature(logits, 1.15)
        self.assertTrue(np.isneginf(adjusted[..., 2]).all())
        p = exp.softmax_rows(adjusted)
        np.testing.assert_array_equal(p[..., 2], np.zeros(p.shape[:-1]))
        np.testing.assert_allclose(p.sum(axis=-1), 1.0, rtol=0.0, atol=2e-15)


if __name__ == "__main__":
    unittest.main()
