"""Pure tests for Phase 5 MCR/LoRA math; no model, NeMo, ORT, or GPU required."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import train_mcr_tdt_lora as mcr  # noqa: E402


class ChunkMaskTests(unittest.TestCase):
    def test_exact_chunk_windows_and_no_future_beyond_right_context(self):
        for frames in (1, 2, 7, 16, 31):
            for q in (2, 4, 7, 14):
                for right in (0, 1, 2, 4, 6):
                    for left in (0, 3, 70, 128):
                        with self.subTest(frames=frames, q=q, right=right, left=left):
                            spec = mcr.ChunkSpec(q, right, left)
                            mask = mcr.chunk_attention_mask_numpy(frames, spec)[0]
                            position = np.arange(frames)
                            start = (position // q) * q
                            lower = np.maximum(0, start - left)
                            upper = np.minimum(frames - 1, start + q - 1 + right)
                            expected = ((position[None, :] >= lower[:, None])
                                        & (position[None, :] <= upper[:, None]))
                            np.testing.assert_array_equal(mask, expected)
                            for query in range(frames):
                                boundary = (query // q) * q + q - 1
                                if boundary + right + 1 < frames:
                                    self.assertFalse(mask[query, boundary + right + 1])
                                # Dynamic chunking is not causal within the chunk.
                                if query + 1 < frames and query + 1 <= boundary:
                                    self.assertTrue(mask[query, query + 1])

    def test_left_history_padding_and_offline_mode(self):
        spec = mcr.ChunkSpec(chunk_size=4, right_context=1, left_context=3)
        mask = mcr.chunk_attention_mask_numpy(12, spec, lengths=[12, 5])
        # Query in second chunk can see three frames before its chunk, not four.
        self.assertTrue(mask[0, 4, 1])
        self.assertFalse(mask[0, 4, 0])
        self.assertTrue(mask[0, 4, 8])  # Q=4 chunk end=7, R=1 -> key 8.
        self.assertFalse(mask[0, 4, 9])
        self.assertFalse(mask[1, 5:, :].any())
        self.assertFalse(mask[1, :, 5:].any())
        offline = mcr.chunk_attention_mask_numpy(12, mcr.ChunkSpec(1, 0, 0, offline=True),
                                                lengths=[12, 5])
        self.assertTrue(offline[0].all())
        self.assertEqual(int(offline[1].sum()), 25)
        self.assertTrue(offline[1, :5, :5].all())
        self.assertFalse(offline[1, 5:, :].any())
        self.assertFalse(offline[1, :, 5:].any())

    def test_mask_rejects_bad_lengths(self):
        with self.assertRaises(ValueError):
            mcr.chunk_attention_mask_numpy(4, mcr.ChunkSpec(2, 0, 70), lengths=[5])
        with self.assertRaises(ValueError):
            mcr.chunk_attention_mask_numpy(0, mcr.ChunkSpec(2, 0, 70))


class DynamicDepthwiseConvTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9917)
        self.x = rng.standard_normal((2, 3, 37))
        self.weight = rng.standard_normal((3, 1, 9)) * 0.2
        self.bias = rng.standard_normal(3) * 0.05

    def test_dynamic_matches_original_at_every_chunk_interior(self):
        q = 11
        dynamic = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias,
                                           mode="dynamic", chunk_size=q)
        original = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias, mode="offline")
        interior = np.zeros(self.x.shape[-1], dtype=bool)
        for start in range(0, self.x.shape[-1], q):
            end = min(self.x.shape[-1], start + q)
            # Four taps on either side are wholly inside the same chunk.
            interior[start + 4:max(start + 4, end - 4)] = True
        self.assertGreater(int(interior.sum()), 0)
        np.testing.assert_allclose(dynamic[:, :, interior], original[:, :, interior], atol=1e-12, rtol=1e-12)

    def test_no_future_tap_crosses_boundary_but_within_chunk_future_remains(self):
        q = 7
        changed = self.x.copy()
        changed[:, :, q:] += 1000.0
        base = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias,
                                        mode="dynamic", chunk_size=q)
        modified = mcr.depthwise_conv_numpy(changed, self.weight, self.bias,
                                            mode="dynamic", chunk_size=q)
        np.testing.assert_array_equal(base[:, :, :q], modified[:, :, :q])
        # It is DCConv, not a causal convolution: a within-chunk future tap matters.
        changed_inside = self.x.copy()
        changed_inside[:, :, 2] += 1000.0
        modified_inside = mcr.depthwise_conv_numpy(changed_inside, self.weight, self.bias,
                                                   mode="dynamic", chunk_size=q)
        self.assertGreater(float(np.max(np.abs(base[:, :, 0] - modified_inside[:, :, 0]))), 1.0)
        causal = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias, mode="causal")
        causal_modified = mcr.depthwise_conv_numpy(changed_inside, self.weight, self.bias, mode="causal")
        np.testing.assert_array_equal(causal[:, :, 0], causal_modified[:, :, 0])

    def test_dynamic_matches_naive_per_chunk_convolution(self):
        q = 5
        got = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias,
                                       mode="dynamic", chunk_size=q)
        half = 4
        expected = np.zeros_like(self.x)
        for start in range(0, self.x.shape[-1], q):
            end = min(self.x.shape[-1], start + q)
            for t in range(start, end):
                for channel in range(self.x.shape[1]):
                    value = self.bias[channel]
                    for tap in range(9):
                        source = t + tap - half
                        # Past history is real; future is restricted to this chunk.
                        if 0 <= source < self.x.shape[-1] and (source <= t or source < end):
                            value += self.x[0, channel, source] * self.weight[channel, 0, tap]
                    expected[0, channel, t] = value
        np.testing.assert_allclose(got[0], expected[0], atol=1e-12, rtol=1e-12)
        self.assertTrue(np.isfinite(got).all())

    def test_packed_gather_geometry_never_reads_next_chunk(self):
        # NumPy emulation of the Torch index_select + packed F.conv1d path.
        for q in (1, 2, 5, 7, 11, 37, 64):
            with self.subTest(q=q):
                starts, indices, valid = mcr.dynamic_chunk_pack_geometry_numpy(37, q, 9)
                gathered = self.x[:, :, np.clip(indices, 0, 36).reshape(-1)]
                gathered = gathered.reshape(2, 3, len(starts), indices.shape[1])
                gathered *= valid[None, None, :, :]
                packed = gathered.transpose(0, 2, 1, 3).reshape(2 * len(starts), 3, -1)
                got = np.zeros((2 * len(starts), 3, q))
                for tap in range(9):
                    got += packed[:, :, tap:tap + q] * self.weight[None, :, 0, tap, None]
                got += self.bias[None, :, None]
                got = got.reshape(2, len(starts), 3, q).transpose(0, 2, 1, 3).reshape(2, 3, -1)[:, :, :37]
                expected = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias,
                                                    mode="dynamic", chunk_size=q)
                np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)
                for chunk, start in enumerate(starts):
                    self.assertFalse(np.any(valid[chunk] & (indices[chunk] >= min(37, start + q))))

    @unittest.skipUnless(mcr.torch is not None, "PyTorch is not installed")
    def test_packed_torch_dynamic_conv_matches_numpy(self):
        torch = mcr.torch
        x = torch.from_numpy(self.x.copy())
        weight = torch.from_numpy(self.weight.copy())
        bias = torch.from_numpy(self.bias.copy())
        for q in (1, 2, 5, 7, 11, 37, 64):
            with self.subTest(q=q):
                got = mcr.dynamic_chunk_depthwise_conv1d(x, weight, bias, q).numpy()
                expected = mcr.depthwise_conv_numpy(self.x, self.weight, self.bias,
                                                    mode="dynamic", chunk_size=q)
                np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)


class LoRAMergeTests(unittest.TestCase):
    def test_merge_equals_manual_dense_update_and_unmerged_forward(self):
        rng = np.random.default_rng(8128)
        base = rng.standard_normal((5, 3))
        a = rng.standard_normal((2, 3)) * 0.1
        b = rng.standard_normal((5, 2)) * 0.1
        x = rng.standard_normal((4, 7, 3))
        bias = rng.standard_normal(5)
        alpha, rank = 6.0, 2
        expected = base + 3.0 * (b @ a)
        merged = mcr.merge_lora_numpy(base, a, b, alpha, rank)
        np.testing.assert_allclose(merged, expected, atol=1e-12, rtol=1e-12)
        unmerged = mcr.lora_linear_numpy(x, base, a, b, alpha, bias)
        manual = x @ expected.T + bias
        np.testing.assert_allclose(unmerged, manual, atol=1e-12, rtol=1e-12)
        zero_b = mcr.merge_lora_numpy(base, a, np.zeros_like(b), alpha, rank)
        np.testing.assert_array_equal(zero_b, base)

    def test_merge_shape_validation(self):
        with self.assertRaises(ValueError):
            mcr.merge_lora_numpy(np.zeros((3, 4)), np.zeros((2, 4)), np.zeros((5, 2)), 4.0)


class LossAndSamplingTests(unittest.TestCase):
    def test_loss_scalars_identity_and_valid_lattice_masking(self):
        rng = np.random.default_rng(555)
        hidden = rng.standard_normal((2, 5, 5))
        logits = rng.standard_normal((2, 5, 4, 7))
        lengths = [5, 3]
        targets = [3, 1]
        identical = mcr.mcr_loss_terms_numpy(1.25, hidden, hidden, logits, logits,
                                             encoded_lengths=lengths, target_lengths=targets)
        self.assertEqual(set(identical), {"total", "task", "encoder_cosine", "joint_kl"})
        self.assertAlmostEqual(identical["total"], 1.25, places=12)
        self.assertAlmostEqual(identical["encoder_cosine"], 0.0, places=12)
        self.assertAlmostEqual(identical["joint_kl"], 0.0, places=12)
        # Invalid positions cannot affect either reduction.
        changed_hidden = hidden.copy()
        changed_hidden[1, 3:] = 1e9
        changed_logits = logits.copy()
        changed_logits[1, 3:] = 1e9
        changed_logits[1, :3, 2:] = -1e9
        changed = mcr.mcr_loss_terms_numpy(1.25, changed_hidden, hidden, changed_logits, logits,
                                           encoded_lengths=lengths, target_lengths=targets)
        for key in identical:
            self.assertAlmostEqual(changed[key], identical[key], places=8)

    def test_joint_kl_matches_manual_distribution_and_temperature_scaling(self):
        teacher = np.array([[[[math.log(0.8), math.log(0.2)]]]])
        student = np.array([[[[math.log(0.5), math.log(0.5)]]]])
        expected = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
        got = mcr.joint_kl_numpy(teacher, student, temperature=1.0, rescale_t_squared=False)
        self.assertAlmostEqual(got, expected, places=12)
        scaled = mcr.joint_kl_numpy(teacher * 1.5, student * 1.5, temperature=1.5,
                                    rescale_t_squared=True)
        self.assertAlmostEqual(scaled, expected * 1.5 ** 2, places=12)
        mask = mcr.lattice_mask_numpy(1, 1, 1, [1], [0])
        self.assertTrue(mask.shape == (1, 1, 1) and mask.item())

    def test_twenty_percent_offline_sampling_statistics_and_menu(self):
        sampler = mcr.ChunkSampler(mcr.DEFAULT_CONFIG["conversion"], seed=77123)
        specs = [sampler.sample() for _ in range(20000)]
        fraction = np.mean([spec.offline for spec in specs])
        # Mean=0.2, standard error~0.00283; this is a >4-sigma-safe band.
        self.assertGreater(fraction, 0.185)
        self.assertLess(fraction, 0.215)
        streaming = [spec for spec in specs if not spec.offline]
        self.assertEqual({spec.chunk_size for spec in streaming}, {2, 4, 7, 14})
        self.assertEqual({spec.right_context for spec in streaming}, {0, 1, 2, 4, 6})
        self.assertEqual({spec.left_context for spec in streaming}, {70, 128})
        self.assertTrue(all(spec.latency_ms == 80 * (spec.chunk_size + spec.right_context)
                            for spec in streaming))
        cfg = dict(mcr.DEFAULT_CONFIG["conversion"])
        cfg["offline_probability"] = 1.0
        self.assertTrue(all(mcr.ChunkSampler(cfg, 1).sample().offline for _ in range(8)))

    def test_numpy_dry_run_builds_24_layers_and_finite_losses(self):
        result = mcr.numpy_dry_run(seed=1234)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["backend"], "numpy")
        self.assertEqual(result["dwconv_layers_built"], 24)
        self.assertFalse(result["model_download"])
        self.assertFalse(result["training_performed"])
        self.assertLess(result["lora_merge_max_abs"], 1e-12)
        self.assertTrue(all(math.isfinite(value) for value in result["losses"].values()))

    def test_example_config_loads_without_nemo_or_torch(self):
        cfg = mcr.load_config(mcr.DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg["lora"]["rank"], 32)
        self.assertEqual(cfg["lora"]["alpha"], 64)
        self.assertEqual(cfg["conversion"]["offline_probability"], 0.2)
        self.assertFalse(cfg["runtime"]["phase5_opt_in"])


if __name__ == "__main__":
    unittest.main()
