"""Pure unit tests for Wave-17 Step 7 fenced TDT-EBD + PFTA blueprint.

Covers only annealing, loss shapes/math, geometry/loss references, the hardware
fence, config validation, INT8/LoRA math and pilot metric arithmetic.  No
model, NeMo, ONNX Runtime, CUDA, training, or network is used.  PyTorch tests
are skipped automatically when torch is not installed.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import train_tdt_ebd_pfta as ebd  # noqa: E402


def _default_cfg() -> dict:
    return copy.deepcopy(ebd.DEFAULT_CONFIG)


def _manual_log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    return x - m - np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))


def _tiny_cfg(token_logits: int = 6, duration_logits: int = 2, blank_index: int = 5) -> dict:
    cfg = _default_cfg()
    cfg["model"].update(
        token_logits=token_logits,
        duration_logits=duration_logits,
        expected_joint_outputs=token_logits + duration_logits,
        blank_index=blank_index,
        duration_values=list(range(duration_logits)),
    )
    ebd.validate_config(cfg)
    return cfg


class ConfigValidationTests(unittest.TestCase):
    def test_default_config_matches_step7_contract(self):
        cfg = ebd.load_config()
        ebd.validate_config(cfg)
        conv = cfg["conversion"]
        self.assertEqual(set(conv["chunk_sizes"]), {2, 4, 7})
        self.assertEqual(set(conv["right_contexts"]), {0, 1, 2})
        self.assertTrue(all(70 <= int(v) <= 128 for v in conv["left_contexts"]))
        self.assertEqual(conv["offline_probability"], 0.20)
        self.assertEqual(conv["pfta"]["schedule"], "linear")
        self.assertEqual(conv["pfta"]["beta_start"], 1.0)
        self.assertEqual(conv["pfta"]["beta_end"], 0.0)
        self.assertEqual(conv["pfta"]["anneal_fraction"], 0.20)
        self.assertTrue(conv["bn_unfold"]["enabled"])
        self.assertEqual(cfg["trainable"]["lora"]["rank"], 16)
        self.assertTrue(set(ebd.REQUIRED_LORA_TARGETS) <= set(cfg["trainable"]["lora"]["targets"]))
        self.assertFalse(cfg["trainable"]["train_decoder"])
        self.assertFalse(cfg["trainable"]["train_joiner"])
        self.assertEqual(cfg["export"]["int8"]["scheme"], "per_channel_symmetric_int8")
        self.assertEqual(cfg["export"]["int8"]["qmax"], 127)
        self.assertEqual(cfg["export"]["int8"]["zero_point"], 0)
        self.assertTrue(cfg["export"]["int8"]["symmetric"])
        self.assertTrue(cfg["export"]["int8"]["per_channel"])
        self.assertEqual(cfg["export"]["int8"]["axis"], 0)
        self.assertEqual(cfg["runtime"]["device"], "cuda")
        self.assertTrue(cfg["runtime"]["cloud_gpu_only"])
        self.assertTrue(100 <= cfg["pilot"]["steps"] <= 200)

    def test_invalid_configs_are_rejected(self):
        def set_in(section, key, value):
            return lambda c: c[section].__setitem__(key, value)

        def set_nested(section, sub, key, value):
            return lambda c: c[section][sub].__setitem__(key, value)

        cases = [
            ("runtime device cpu", set_in("runtime", "device", "cpu")),
            ("cloud_gpu_only false", set_in("runtime", "cloud_gpu_only", False)),
            ("precision fp8", set_in("runtime", "precision", "fp8")),
            ("offline_probability > 1", set_in("conversion", "offline_probability", 1.2)),
            ("offline_probability < 0", set_in("conversion", "offline_probability", -0.1)),
            ("left context below 70", set_in("conversion", "left_contexts", [69, 128])),
            ("left context above 128", set_in("conversion", "left_contexts", [70, 129])),
            ("empty left contexts", set_in("conversion", "left_contexts", [])),
            ("Q outside {2,4,7}", set_in("conversion", "chunk_sizes", [2, 3, 7])),
            ("empty chunk sizes", set_in("conversion", "chunk_sizes", [])),
            ("R outside {0,1,2}", set_in("conversion", "right_contexts", [0, 1, 3])),
            ("negative R", set_in("conversion", "right_contexts", [-1, 0])),
            ("anneal fraction 0", set_nested("conversion", "pfta", "anneal_fraction", 0.0)),
            ("anneal fraction > 1", set_nested("conversion", "pfta", "anneal_fraction", 1.2)),
            ("beta_start != 1", set_nested("conversion", "pfta", "beta_start", 0.5)),
            ("beta_end != 0", set_nested("conversion", "pfta", "beta_end", 0.1)),
            ("unsupported schedule", set_nested("conversion", "pfta", "schedule", "cosine")),
            ("pfta disabled", set_nested("conversion", "pfta", "enabled", False)),
            ("bn_unfold disabled", set_nested("conversion", "bn_unfold", "enabled", False)),
            ("bn_unfold eps 0", set_nested("conversion", "bn_unfold", "eps", 0.0)),
            ("fold_back false", set_nested("conversion", "bn_unfold", "fold_back_at_export", False)),
            ("decoder unfrozen", set_in("trainable", "train_decoder", True)),
            ("joiner unfrozen", set_in("trainable", "train_joiner", True)),
            ("lora rank != 16", set_nested("trainable", "lora", "rank", 8)),
            ("lora alpha <= 0", set_nested("trainable", "lora", "alpha", 0.0)),
            ("lora dropout >= 1", set_nested("trainable", "lora", "dropout", 1.0)),
            ("lora missing FFN", set_nested(
                "trainable", "lora", "targets",
                ["linear_q", "linear_k", "linear_v", "linear_out"])),
            ("lora missing Q", set_nested(
                "trainable", "lora", "targets",
                ["linear_k", "linear_v", "linear_out", "ffn_linear1", "ffn_linear2"])),
            ("lora unknown target", set_nested(
                "trainable", "lora", "targets",
                ["linear_q", "linear_k", "linear_v", "linear_out", "ffn_linear1", "ffn_linear2", "gate"])),
            ("negative token KL weight", set_in("loss", "lambda_token_kl", -0.1)),
            ("negative dur KL weight", set_in("loss", "lambda_dur_kl", -0.1)),
            ("negative anti-blank weight", set_in("loss", "lambda_anti_blank", -0.1)),
            ("zero temperature", set_in("loss", "temperature", 0.0)),
            ("unknown hinge", set_in("loss", "anti_blank_hinge", "l1")),
            ("zero lr", set_in("optim", "learning_rate", 0.0)),
            ("bad betas", set_in("optim", "betas", [0.9, 1.0])),
            ("zero max_steps", set_in("optim", "max_steps", 0)),
            ("pilot steps 99", set_in("pilot", "steps", 99)),
            ("pilot steps 201", set_in("pilot", "steps", 201)),
            ("pilot steps float", set_in("pilot", "steps", 150.0)),
            ("pilot usd negative", set_in("pilot", "usd_per_hour", -2.0)),
            ("pilot min_steps changed", set_in("pilot", "min_steps", 50)),
            ("pilot max_steps changed", set_in("pilot", "max_steps", 500)),
            ("empty cost targets", set_in("pilot", "target_audio_hours", [])),
            ("batch size 0", set_in("data", "batch_size", 0)),
            ("min duration >= max", lambda c: c["data"].update(min_duration=5.0, max_duration=5.0)),
            ("int8 not symmetric", set_nested("export", "int8", "symmetric", False)),
            ("int8 not per-channel", set_nested("export", "int8", "per_channel", False)),
            ("int8 zero point != 0", set_nested("export", "int8", "zero_point", 3)),
            ("int8 qmax != 127", set_nested("export", "int8", "qmax", 255)),
            ("int8 axis != 0", set_nested("export", "int8", "axis", 1)),
            ("int8 scheme wrong", set_nested("export", "int8", "scheme", "dynamic_int8")),
            ("joint outputs mismatch", set_in("model", "expected_joint_outputs", 1029)),
            ("blank index out of range", set_in("model", "blank_index", 1025)),
            ("duration values length mismatch", set_in("model", "duration_values", [0, 1, 2, 3])),
            ("duration values not increasing", set_in("model", "duration_values", [0, 2, 1, 3, 4])),
            ("layers != 24", set_in("model", "expected_layers", 23)),
            ("conv kernel != 9", set_in("model", "expected_conv_kernel", 7)),
        ]
        for name, mutate in cases:
            with self.subTest(case=name):
                cfg = _default_cfg()
                mutate(cfg)
                with self.assertRaises(ValueError):
                    ebd.validate_config(cfg)

    def test_config_deep_merge_and_json_override(self):
        with self.assertRaises(ValueError):
            ebd._deep_merge(ebd.DEFAULT_CONFIG, {"runtime": {"not_a_key": 1}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps({"pilot": {"steps": 120, "usd_per_hour": 1.75}}), encoding="utf-8")
            cfg = ebd.load_config(path)
            self.assertEqual(cfg["pilot"]["steps"], 120)
            self.assertEqual(cfg["pilot"]["usd_per_hour"], 1.75)
            self.assertEqual(cfg["conversion"]["chunk_sizes"], [2, 4, 7])
            path.write_text(json.dumps({"pilot": {"steps": 99}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ebd.load_config(path)

    def test_pilot_steps_bounds(self):
        self.assertEqual(ebd.validate_pilot_steps(100), 100)
        self.assertEqual(ebd.validate_pilot_steps(200), 200)
        for bad in (99, 201, 0, -5, 150.0, "150", True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ebd.validate_pilot_steps(bad)

    def test_trainable_estimate_arithmetic(self):
        est = ebd.estimate_trainable_parameters(ebd.DEFAULT_CONFIG)
        self.assertEqual(est["lora_attn_parameters"], 3_145_728)
        self.assertEqual(est["lora_ffn_parameters"], 7_864_320)
        self.assertEqual(est["lora_parameters"], 11_010_048)
        self.assertEqual(est["dwconv_kernel_weights"], 221_184)
        self.assertEqual(est["dwconv_bias"], 24_576)
        self.assertEqual(est["bn_unfold_affine_parameters"], 49_152)
        self.assertEqual(est["norms_parameters"], 294_912)
        self.assertEqual(est["trainable_parameters"], 11_550_720)
        self.assertAlmostEqual(est["trainable_percent_of_600m"], 1.92512, places=5)
        self.assertEqual(est["single_ffn_reference_trainable_parameters"], 7_618_560)
        self.assertAlmostEqual(est["single_ffn_reference_percent_of_600m"], 1.26976, places=5)
        self.assertIn("two Macaron FFNs", est["note"])


class GeometryTests(unittest.TestCase):
    def test_sampler_matches_plan_menus_and_offline_rate(self):
        sampler = ebd.ChunkGeometrySampler(ebd.DEFAULT_CONFIG["conversion"], seed=77123)
        specs = [sampler.sample() for _ in range(20000)]
        offline_fraction = float(np.mean([spec.offline for spec in specs]))
        self.assertGreater(offline_fraction, 0.185)
        self.assertLess(offline_fraction, 0.215)
        streaming = [spec for spec in specs if not spec.offline]
        self.assertEqual({spec.chunk_size for spec in streaming}, {2, 4, 7})
        self.assertEqual({spec.right_context for spec in streaming}, {0, 1, 2})
        self.assertEqual({spec.left_context for spec in streaming}, {70, 128})
        self.assertTrue(all(spec.latency_ms == 80.0 * (spec.chunk_size + spec.right_context)
                            for spec in streaming))
        self.assertTrue(all(spec.attention_context == [spec.left_context, spec.chunk_size, spec.right_context]
                            for spec in streaming))
        offline = [spec for spec in specs if spec.offline]
        self.assertTrue(all(spec.attention_context == [-1, -1] and spec.latency_ms is None for spec in offline))
        cfg = dict(ebd.DEFAULT_CONFIG["conversion"])
        cfg["offline_probability"] = 1.0
        self.assertTrue(all(ebd.ChunkGeometrySampler(cfg, 1).sample().offline for _ in range(16)))

    def test_attention_mask_respects_chunk_cache_geometry(self):
        frames = 23
        for q, right, left in ((4, 1, 70), (2, 0, 70), (7, 2, 6)):
            spec = ebd.ChunkSpec(q, right, left)
            mask = ebd.chunk_attention_mask_numpy(frames, spec)[0]
            pos = np.arange(frames)
            start = (pos // q) * q
            lower = np.maximum(0, start - left)
            upper = np.minimum(frames - 1, start + q - 1 + right)
            expected = (pos[None, :] >= lower[:, None]) & (pos[None, :] <= upper[:, None])
            np.testing.assert_array_equal(mask, expected)
            for query in range(frames):
                boundary = (query // q) * q + q - 1
                if boundary + right + 1 < frames:
                    self.assertFalse(mask[query, boundary + right + 1])
                if query + 1 < frames and query + 1 <= boundary:
                    self.assertTrue(mask[query, query + 1])
        lengths = ebd.chunk_attention_mask_numpy(12, ebd.ChunkSpec(4, 1, 3), lengths=[12, 5])
        self.assertTrue(lengths[0, 4, 1])
        self.assertFalse(lengths[0, 4, 0])
        self.assertTrue(lengths[0, 4, 8])
        self.assertFalse(lengths[0, 4, 9])
        self.assertFalse(lengths[1, 5:, :].any())
        self.assertFalse(lengths[1, :, 5:].any())
        offline = ebd.chunk_attention_mask_numpy(12, ebd.ChunkSpec(1, 0, 0, offline=True), lengths=[12, 5])
        self.assertTrue(offline[0].all())
        self.assertEqual(int(offline[1].sum()), 25)
        self.assertFalse(offline[1, 5:, :].any())
        with self.assertRaises(ValueError):
            ebd.chunk_attention_mask_numpy(4, ebd.ChunkSpec(2, 0, 70), lengths=[5])
        with self.assertRaises(ValueError):
            ebd.chunk_attention_mask_numpy(0, ebd.ChunkSpec(2, 0, 70))

    def test_sampler_state_roundtrip(self):
        a = ebd.ChunkGeometrySampler(ebd.DEFAULT_CONFIG["conversion"], seed=5)
        b = ebd.ChunkGeometrySampler(ebd.DEFAULT_CONFIG["conversion"], seed=999)
        for _ in range(7):
            a.sample()
        b.load_state_dict(a.state_dict())
        self.assertEqual([a.sample() for _ in range(20)], [b.sample() for _ in range(20)])


class PFTATests(unittest.TestCase):
    def test_beta_schedule_linear_first_twenty_percent(self):
        self.assertEqual(ebd.anneal_steps_for(100, 0.20), 20)
        self.assertEqual(ebd.anneal_steps_for(150, 0.20), 30)
        self.assertEqual(ebd.anneal_steps_for(101, 0.20), 21)
        self.assertEqual(ebd.anneal_steps_for(1, 0.20), 1)
        self.assertAlmostEqual(ebd.beta_for_step(0, 100, 0.20), 1.0, places=12)
        self.assertAlmostEqual(ebd.beta_for_step(10, 100, 0.20), 0.5, places=12)
        self.assertAlmostEqual(ebd.beta_for_step(19, 100, 0.20), 0.05, places=12)
        self.assertEqual(ebd.beta_for_step(20, 100, 0.20), 0.0)
        self.assertEqual(ebd.beta_for_step(50, 100, 0.20), 0.0)
        self.assertAlmostEqual(ebd.beta_for_step(99, 100, 1.0), 0.01, places=12)
        self.assertEqual(ebd.beta_for_step(100, 100, 1.0), 0.0)
        schedule = ebd.beta_schedule_numpy(150, 0.20)
        self.assertEqual(schedule.shape, (150,))
        self.assertEqual(schedule[0], 1.0)
        self.assertEqual(schedule[29], 1.0 - 29.0 / 30.0)
        self.assertEqual(schedule[30], 0.0)
        self.assertTrue(np.all(np.diff(schedule) <= 1e-12))
        for args in ((-1, 100, 0.2), (0, 0, 0.2), (0, 100, 0.0), (0, 100, 1.5)):
            with self.assertRaises(ValueError):
                ebd.beta_for_step(*args)
        for args in ((0, 0.2), (100, 0.0), (100, -0.1)):
            with self.assertRaises(ValueError):
                ebd.anneal_steps_for(*args)

    def test_pfta_conv_beta_limits_and_linearity(self):
        rng = np.random.default_rng(9917)
        x = rng.standard_normal((2, 3, 29))
        weight = rng.standard_normal((3, 1, 9)) * 0.2
        bias = rng.standard_normal(3) * 0.05
        offline = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=5, beta=1.0, mode="offline")
        one_chunk = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=29, beta=1.0, mode="dynamic")
        np.testing.assert_allclose(one_chunk, offline, atol=1e-12, rtol=1e-12)
        causal = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=5, beta=0.0, mode="causal")
        for q in (2, 4, 7, 29):
            dyn0 = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=0.0, mode="dynamic")
            np.testing.assert_allclose(dyn0, causal, atol=1e-12, rtol=1e-12)
        q = 7
        dyn1 = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=1.0, mode="dynamic")
        dyn0 = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=0.0, mode="dynamic")
        dyn_half = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=q, beta=0.5, mode="dynamic")
        # For fixed chunking, output is affine in beta: y(beta) = past+bias + beta*future.
        np.testing.assert_allclose(dyn_half, 0.5 * (dyn1 + dyn0), atol=1e-12, rtol=1e-12)
        self.assertGreater(float(np.max(np.abs(dyn1 - causal))), 1e-6)

    def test_pfta_zero_future_influence_at_beta_zero_and_preserved_polarity(self):
        rng = np.random.default_rng(123)
        x = rng.standard_normal((1, 2, 24))
        weight = rng.standard_normal((2, 1, 9))
        bias = rng.standard_normal(2)
        causal = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=4, beta=0.0, mode="causal")
        changed = x.copy()
        changed[:, :, 10:] += 1000.0
        causal_changed = ebd.pfta_dwconv_numpy(changed, weight, bias, chunk_size=4, beta=0.0, mode="causal")
        np.testing.assert_array_equal(causal[:, :, :10], causal_changed[:, :, :10])
        self.assertGreater(float(np.max(np.abs(causal[:, :, 10:] - causal_changed[:, :, 10:]))), 1.0)
        # Future perturbation crosses into frames 8..9 for a chunk ending at 10 when beta > 0.
        dyn1 = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=7, beta=1.0, mode="dynamic")
        dyn1_changed = ebd.pfta_dwconv_numpy(changed, weight, bias, chunk_size=7, beta=1.0, mode="dynamic")
        self.assertGreater(float(np.max(np.abs(dyn1[0, :, 8:10] - dyn1_changed[0, :, 8:10]))), 1.0)
        # Manual causal reference: same center alignment, future taps simply absent (no sign flip).
        half = 4
        manual = np.zeros_like(x)
        for t in range(24):
            for j in range(half + 1):
                src = t + j - half
                if src >= 0:
                    manual[:, :, t:t + 1] += x[:, :, src:src + 1] * weight[None, :, 0, j, None]
            manual[:, :, t:t + 1] += bias[None, :, None]
        np.testing.assert_allclose(causal, manual, atol=1e-12, rtol=1e-12)
        diag = ebd.future_tap_diagnostics_numpy(weight)
        self.assertGreaterEqual(diag["future_energy_fraction_max"], diag["future_energy_fraction_mean"])
        self.assertEqual(len(diag["per_channel"]), 2)
        self.assertAlmostEqual(diag["future_energy_fraction_max"], max(diag["per_channel"]), places=12)

    def test_pfta_validation(self):
        x = np.zeros((1, 2, 8))
        weight = np.zeros((2, 1, 9))
        for kwargs in ({"beta": 1.2}, {"beta": -0.1}, {"beta": float("nan")},
                       {"mode": "min_phase"}, {"chunk_size": 0}):
            base = {"chunk_size": 4, "beta": 1.0, "mode": "dynamic"}
            base.update(kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ebd.pfta_dwconv_numpy(x, weight, None, **base)
        with self.assertRaises(ValueError):
            ebd.pfta_dwconv_numpy(x, np.zeros((2, 1, 8)), None, chunk_size=4, beta=1.0)
        with self.assertRaises(ValueError):
            ebd.pfta_dwconv_numpy(x, weight, np.zeros(3), chunk_size=4, beta=1.0)
        with self.assertRaises(ValueError):
            ebd.pfta_dwconv_numpy(np.zeros((2, 8)), weight, None, chunk_size=4, beta=1.0)
        # 2D weight [C,K] is accepted and equivalent to [C,1,K].
        rng = np.random.default_rng(4)
        w3 = rng.standard_normal((2, 1, 9))
        a = ebd.pfta_dwconv_numpy(rng.standard_normal((1, 2, 12)) * 0 + 1.0, w3, None, chunk_size=4, beta=0.7)
        b = ebd.pfta_dwconv_numpy(np.ones((1, 2, 12)), w3[:, 0, :], None, chunk_size=4, beta=0.7)
        np.testing.assert_allclose(a, b, atol=1e-12)


class BNUnfoldTests(unittest.TestCase):
    def test_bn_unfold_affine_matches_batchnorm_eval_formula(self):
        rng = np.random.default_rng(77)
        gamma = rng.uniform(0.3, 2.5, 6)
        beta = rng.normal(size=6)
        mean = rng.normal(size=6)
        var = rng.uniform(0.05, 2.0, 6)
        eps = 1e-5
        scale, shift = ebd.bn_unfold_affine_numpy(gamma, beta, mean, var, eps)
        np.testing.assert_allclose(scale, gamma / np.sqrt(var + eps), atol=1e-14)
        np.testing.assert_allclose(shift, beta - mean * scale, atol=1e-14)
        x = rng.standard_normal((2, 6, 9))
        got = ebd.bn_unfold_forward_numpy(x, gamma, beta, mean, var, eps)
        expected = (x - mean[None, :, None]) / np.sqrt(var[None, :, None] + eps) * gamma[None, :, None] + beta[None, :, None]
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)

    def test_fold_affine_into_conv_is_exact_and_zero_extra_params(self):
        rng = np.random.default_rng(88)
        channels, frames = 5, 19
        x = rng.standard_normal((1, channels, frames))
        weight = rng.standard_normal((channels, 1, 9)) * 0.2
        bias = rng.standard_normal(channels) * 0.1
        scale, shift = ebd.bn_unfold_affine_numpy(
            rng.uniform(0.4, 1.9, channels), rng.normal(size=channels),
            rng.normal(size=channels), rng.uniform(0.1, 1.5, channels), 1e-5,
        )
        w_folded, b_folded = ebd.fold_bn_unfold_into_conv_numpy(weight, bias, scale, shift)
        self.assertEqual(w_folded.shape, weight.shape)
        self.assertEqual(b_folded.shape, bias.shape)
        y_unfold = ebd.pfta_dwconv_numpy(x, weight, bias, chunk_size=4, beta=1.0, mode="offline")
        y_unfold = y_unfold * scale[None, :, None] + shift[None, :, None]
        y_folded = ebd.pfta_dwconv_numpy(x, w_folded, b_folded, chunk_size=4, beta=1.0, mode="offline")
        np.testing.assert_allclose(y_unfold, y_folded, atol=1e-12, rtol=1e-12)
        w_nb, b_nb = ebd.fold_bn_unfold_into_conv_numpy(weight, None, scale, shift)
        np.testing.assert_allclose(w_nb, weight * scale[:, None, None], atol=1e-14)
        np.testing.assert_allclose(b_nb, shift, atol=1e-14)
        w2, b2 = ebd.fold_bn_unfold_into_conv_numpy(weight[:, 0, :], bias, scale, shift)
        np.testing.assert_allclose(w2, w_folded, atol=1e-14)
        np.testing.assert_allclose(b2, b_folded, atol=1e-14)

    def test_bn_unfold_diagnostics_flags_spike_layers_without_hardcoding(self):
        layers, channels = 24, 8
        gammas = [np.full(channels, 1.0) for _ in range(layers)]
        variances = [np.full(channels, 1.0) for _ in range(layers)]
        gammas[1] = np.full(channels, 4.07)
        gammas[22] = np.full(channels, 7.52)
        diag = ebd.bn_unfold_layer_diagnostics(gammas, variances, eps=1e-12, spike_warn_scale=3.0)
        self.assertEqual(diag["spike_layers"], [1, 22])
        self.assertEqual([row["layer_name"] for row in diag["layers"]][:2], ["L00", "L01"])
        self.assertAlmostEqual(diag["layers"][1]["max_abs_scale"], 4.07, places=9)
        self.assertAlmostEqual(diag["layers"][22]["max_abs_scale"], 7.52, places=9)
        self.assertAlmostEqual(diag["max_abs_scale"], 7.52, places=9)
        self.assertEqual(len(diag["layers"]), 24)
        clean = ebd.bn_unfold_layer_diagnostics(
            [np.full(channels, 1.0) for _ in range(3)], [np.full(channels, 1.0) for _ in range(3)], eps=1e-12
        )
        self.assertEqual(clean["spike_layers"], [])
        named = ebd.bn_unfold_layer_diagnostics(
            [np.array([4.07, 1.0]), np.array([1.0, 1.0])], [np.ones(2), np.ones(2)],
            eps=1e-12, layer_names=["enc.0.conv", "enc.1.conv"],
        )
        self.assertEqual(named["spike_layers"], [0])
        self.assertEqual(named["layers"][0]["layer_name"], "enc.0.conv")

    def test_bn_unfold_validation(self):
        with self.assertRaises(ValueError):
            ebd.bn_unfold_affine_numpy(np.ones(3), np.ones(2), np.ones(3), np.ones(3))
        with self.assertRaises(ValueError):
            ebd.bn_unfold_affine_numpy(np.ones(3), np.ones(3), np.ones(3), np.array([1.0, -0.1, 1.0]))
        with self.assertRaises(ValueError):
            ebd.bn_unfold_affine_numpy(np.ones(3), np.ones(3), np.ones(3), np.ones(3), eps=0.0)
        with self.assertRaises(ValueError):
            ebd.bn_unfold_forward_numpy(np.zeros((2, 4, 5)), np.ones(3), np.ones(3), np.ones(3), np.ones(3))
        with self.assertRaises(ValueError):
            ebd.fold_bn_unfold_into_conv_numpy(np.zeros((2, 1, 9)), None, np.ones(3), np.ones(3))
        with self.assertRaises(ValueError):
            ebd.bn_unfold_layer_diagnostics([np.ones(3)], [np.ones(3), np.ones(3)])
        with self.assertRaises(ValueError):
            ebd.bn_unfold_layer_diagnostics([np.ones(3)], [np.array([1.0, -1.0, 1.0])])


class TDTLossTests(unittest.TestCase):
    def test_split_joint_logits_shapes_and_errors(self):
        logits = np.zeros((2, 3, 4, 7))
        tok, dur = ebd.split_tdt_logits_numpy(logits, token_logits=5, duration_logits=2)
        self.assertEqual(tok.shape, (2, 3, 4, 5))
        self.assertEqual(dur.shape, (2, 3, 4, 2))
        with self.assertRaises(ValueError):
            ebd.split_tdt_logits_numpy(logits, token_logits=6, duration_logits=2)
        with self.assertRaises(ValueError):
            ebd.split_tdt_logits_numpy(np.zeros((2, 3, 4, 8)), token_logits=5, duration_logits=2)

    def test_viterbi_path_reaches_terminal_and_marks_emissions(self):
        rng = np.random.default_rng(2026)
        batch, frames, token_vocab, blank, dvals = 2, 10, 8, 7, [0, 1, 2, 3]
        targets = np.asarray([[2, 4, 1], [3, 5, 0]], dtype=np.int64)
        lengths = np.asarray([2, 3], dtype=np.int64)
        slots = 4
        tok_lp = _manual_log_softmax(rng.standard_normal((batch, frames, slots, token_vocab)))
        dur_lp = _manual_log_softmax(rng.standard_normal((batch, frames, slots, len(dvals))))
        path_mask, emit_mask, paths = ebd.tdt_viterbi_batch_masks_numpy(
            tok_lp, dur_lp, targets, lengths, dvals, blank
        )
        self.assertEqual(path_mask.dtype, bool)
        self.assertEqual(path_mask.shape, (batch, frames, slots))
        self.assertEqual(emit_mask.shape, path_mask.shape)
        self.assertTrue(np.all(emit_mask <= path_mask))
        self.assertEqual([int(emit_mask[b].sum()) for b in range(batch)], [2, 3])
        for b in range(batch):
            steps = paths[b]["steps"]
            u_len = int(lengths[b])
            self.assertEqual(paths[b]["target_length"], u_len)
            cur_t, cur_u = 0, 0
            emitted_targets = []
            for (t, u, label, d) in steps:
                self.assertEqual((t, u), (cur_t, cur_u))
                nt, nu = t + d, u
                if label == blank:
                    self.assertGreater(d, 0)
                else:
                    nu = u + 1
                    emitted_targets.append(label)
                self.assertLessEqual(nt, frames)
                self.assertLessEqual(nu, u_len)
                if label != blank:
                    self.assertEqual(label, int(targets[b, u]))
                cur_t, cur_u = nt, nu
            self.assertEqual((cur_t, cur_u), (frames, u_len))
            self.assertEqual(emitted_targets, targets[b, :u_len].tolist())
            for (t, u) in paths[b]["positions"]:
                self.assertTrue(path_mask[b, t, u])
            self.assertFalse(path_mask[b, :, u_len + 1:].any())
            self.assertTrue(math.isfinite(paths[b]["score"]))
            self.assertEqual(paths[b]["score"], float(np.sum([
                tok_lp[b, t, u, label] + dur_lp[b, t, u, dvals.index(d)]
                for (t, u, label, d) in steps
            ])))
        self.assertEqual(path_mask.shape[0], len(paths))

    def test_viterbi_empty_targets_and_unreachable(self):
        rng = np.random.default_rng(5)
        tok = _manual_log_softmax(rng.standard_normal((1, 3, 1, 4)))
        dur = _manual_log_softmax(rng.standard_normal((1, 3, 1, 3)))
        pm, em, paths = ebd.tdt_viterbi_batch_masks_numpy(
            tok, dur, np.zeros((1, 0), dtype=np.int64), [0], [0, 1, 2], blank_index=3
        )
        self.assertFalse(em.any())
        self.assertTrue(all(s[2] == 3 for s in paths[0]["steps"]))
        self.assertTrue(all(s[3] > 0 for s in paths[0]["steps"]))
        self.assertEqual(sum(s[3] for s in paths[0]["steps"]), 3)
        self.assertEqual(int(pm[0].sum()), len(paths[0]["steps"]))
        # Only duration 0 -> blanks can never advance time -> unreachable (T,U).
        with self.assertRaises(ValueError):
            ebd.tdt_viterbi_path_numpy(
                np.zeros((3, 1, 4)), np.zeros((3, 1, 1)), [], [0], blank_index=3
            )
        with self.assertRaises(ValueError):
            ebd.tdt_viterbi_batch_masks_numpy(
                tok, dur, np.asarray([[3]]), [1], [0, 1, 2], blank_index=3
            )
        # Target equal to blank is invalid.
        with self.assertRaises(ValueError):
            ebd.tdt_viterbi_path_numpy(
                np.zeros((2, 2, 4)), np.zeros((2, 2, 2)), [3], [0, 1], blank_index=3
            )
        with self.assertRaises(ValueError):
            ebd.tdt_viterbi_path_numpy(
                np.full((2, 1, 4), np.nan), np.zeros((2, 1, 2)), [], [0, 1], blank_index=3
            )
        with self.assertRaises(ValueError):
            ebd.tdt_viterbi_batch_masks_numpy(
                tok, dur, np.zeros((1, 1), dtype=np.int64), [2], [0, 1, 2], blank_index=3
            )

    def test_viterbi_path_nll_reference_matches_manual(self):
        rng = np.random.default_rng(31)
        logits = rng.standard_normal((1, 2, 2, 7))  # token_logits=4, duration_logits=3
        paths = [{"steps": [(0, 0, 2, 1), (1, 1, 3, 1)]}]
        dvals = [0, 1, 2]
        manual = 0.0
        for (t, u, label, d) in paths[0]["steps"]:
            tok_lp = _manual_log_softmax(logits[0, t, u, :4])
            dur_lp = _manual_log_softmax(logits[0, t, u, 4:])
            manual += -(tok_lp[label] + dur_lp[dvals.index(d)])
        manual /= 2.0
        got = ebd.viterbi_path_nll_numpy(
            logits, paths, dvals, token_logits=4, duration_logits=3, blank_index=3
        )
        self.assertAlmostEqual(got, manual, places=12)
        empty = ebd.viterbi_path_nll_numpy(
            logits, [{"steps": []}], dvals, token_logits=4, duration_logits=3, blank_index=3
        )
        self.assertEqual(empty, 0.0)
        with self.assertRaises(ValueError):
            ebd.viterbi_path_nll_numpy(
                logits, [{"steps": [(0, 0, 2, 5)]}], dvals, token_logits=4, duration_logits=3, blank_index=3
            )
        with self.assertRaises(ValueError):
            ebd.viterbi_path_nll_numpy(
                logits, paths, dvals, token_logits=5, duration_logits=3, blank_index=3
            )

    def test_token_kl_manual_masking_and_temperature(self):
        rng = np.random.default_rng(101)
        tl, dl = 6, 2
        teacher = rng.standard_normal((2, 3, 4, tl + dl))
        student = rng.standard_normal((2, 3, 4, tl + dl))
        mask = np.zeros((2, 3, 4), dtype=bool)
        mask[0, 0, 1] = True
        mask[0, 2, 0] = True
        mask[1, 1, 3] = True
        got = ebd.token_kl_numpy(teacher, student, mask, token_logits=tl, duration_logits=dl)
        manual_kls = []
        for idx in zip(*np.nonzero(mask)):
            p = _manual_log_softmax(teacher[idx][:tl])
            q = _manual_log_softmax(student[idx][:tl])
            manual_kls.append(float(np.sum(np.exp(p) * (p - q))))
        self.assertAlmostEqual(got, float(np.mean(manual_kls)), places=12)
        self.assertAlmostEqual(
            ebd.token_kl_numpy(teacher, teacher, mask, token_logits=tl, duration_logits=dl), 0.0, places=12
        )
        changed = teacher.copy()
        student2 = student.copy()
        changed[~mask] = 1e6
        student2[~mask] = -1e6
        student2[..., tl:] = 1e6  # duration slice must not affect token KL
        self.assertAlmostEqual(
            ebd.token_kl_numpy(changed, student2, mask, token_logits=tl, duration_logits=dl), got, places=10
        )
        # Temperature scaling: T^2 * KL(softmax(teacher/T) || softmax(student/T)).
        temp = 1.7
        t_scaled = rng.standard_normal(teacher.shape) * 0.5
        s_scaled = rng.standard_normal(student.shape) * 0.5
        rescaled = ebd.token_kl_numpy(t_scaled, s_scaled, mask, token_logits=tl, duration_logits=dl,
                                      temperature=1.0, rescale_t_squared=False)
        temp_rescaled = ebd.token_kl_numpy(t_scaled * temp, s_scaled * temp, mask, token_logits=tl,
                                           duration_logits=dl, temperature=temp, rescale_t_squared=True)
        self.assertAlmostEqual(temp_rescaled, rescaled * temp ** 2, places=10)
        temp_raw = ebd.token_kl_numpy(t_scaled * temp, s_scaled * temp, mask, token_logits=tl,
                                      duration_logits=dl, temperature=temp, rescale_t_squared=False)
        self.assertAlmostEqual(temp_raw, rescaled, places=10)
        none = np.zeros_like(mask)
        self.assertEqual(ebd.token_kl_numpy(teacher, student, none, token_logits=tl, duration_logits=dl), 0.0)
        with self.assertRaises(ValueError):
            ebd.token_kl_numpy(teacher, student, mask.astype(np.int64), token_logits=tl, duration_logits=dl)
        with self.assertRaises(ValueError):
            ebd.token_kl_numpy(teacher, student[..., :-1], mask, token_logits=tl, duration_logits=dl)
        with self.assertRaises(ValueError):
            ebd.token_kl_numpy(teacher, student, mask, token_logits=tl, duration_logits=dl, temperature=0.0)

    def test_duration_kl_only_uses_duration_slice_on_emit_mask(self):
        rng = np.random.default_rng(202)
        tl, dl = 6, 3
        teacher = rng.standard_normal((2, 2, 3, tl + dl))
        student = rng.standard_normal((2, 2, 3, tl + dl))
        emit = np.zeros((2, 2, 3), dtype=bool)
        emit[0, 1, 2] = True
        emit[1, 0, 0] = True
        got = ebd.duration_kl_numpy(teacher, student, emit, token_logits=tl, duration_logits=dl)
        manual = []
        for idx in zip(*np.nonzero(emit)):
            p = _manual_log_softmax(teacher[idx][tl:tl + dl])
            q = _manual_log_softmax(student[idx][tl:tl + dl])
            manual.append(float(np.sum(np.exp(p) * (p - q))))
        self.assertAlmostEqual(got, float(np.mean(manual)), places=12)
        self.assertEqual(
            ebd.duration_kl_numpy(teacher, teacher, emit, token_logits=tl, duration_logits=dl), 0.0
        )
        changed_teacher = teacher.copy()
        changed_student = student.copy()
        changed_teacher[..., :tl] = 500.0
        changed_student[..., :tl] = -500.0
        changed_student[~emit] = 1e7
        self.assertAlmostEqual(
            ebd.duration_kl_numpy(changed_teacher, changed_student, emit, token_logits=tl, duration_logits=dl),
            got, places=10,
        )
        changed_student2 = student.copy()
        changed_student2[..., tl] += 3.0  # boost duration bin 0 only (not a constant shift)
        self.assertNotAlmostEqual(
            ebd.duration_kl_numpy(teacher, changed_student2, emit, token_logits=tl, duration_logits=dl), got, places=6
        )
        self.assertEqual(
            ebd.duration_kl_numpy(teacher, student, np.zeros_like(emit), token_logits=tl, duration_logits=dl), 0.0
        )

    def test_anti_blank_hinge_positive_part_squared(self):
        tl, dl, blank = 5, 2, 4
        causal = np.zeros((1, 1, 2, tl + dl))
        offline = np.zeros((1, 1, 2, tl + dl))
        # Position (0,0,0): causal blank logit 0, offline blank logit 2 -> hinge 0.
        causal[0, 0, 0, :tl] = [1.0, 0.5, 0.0, -0.5, 0.0]
        offline[0, 0, 0, :tl] = [1.0, 0.5, 0.0, -0.5, 2.0]
        # Position (0,0,1): causal blank logit 3, offline blank logit 0 -> positive hinge.
        causal[0, 0, 1, :tl] = [0.0, 0.0, 0.0, 0.0, 3.0]
        offline[0, 0, 1, :tl] = [0.0, 0.0, 0.0, 0.0, 0.0]
        mask = np.asarray([[[True, True]]])
        got = ebd.anti_blank_hinge_numpy(causal, offline, mask, token_logits=tl, duration_logits=dl, blank_index=blank)
        lp_c = _manual_log_softmax(causal[0, 0, 1, :tl])[blank]
        lp_o = _manual_log_softmax(offline[0, 0, 1, :tl])[blank]
        self.assertGreater(lp_c, lp_o)
        expected = (0.0 ** 2 + (lp_c - lp_o) ** 2) / 2.0
        self.assertAlmostEqual(got, expected, places=12)
        only_first = np.asarray([[[True, False]]])
        self.assertEqual(
            ebd.anti_blank_hinge_numpy(causal, offline, only_first, token_logits=tl, duration_logits=dl, blank_index=blank),
            0.0,
        )
        # Direction matters: swapping causal/offline makes position 0 positive, position 1 zero.
        swapped = ebd.anti_blank_hinge_numpy(offline, causal, mask, token_logits=tl, duration_logits=dl, blank_index=blank)
        lp_0_c = _manual_log_softmax(offline[0, 0, 0, :tl])[blank]
        lp_0_o = _manual_log_softmax(causal[0, 0, 0, :tl])[blank]
        self.assertAlmostEqual(swapped, ((lp_0_c - lp_0_o) ** 2) / 2.0, places=12)
        # Duration slice is ignored.
        causal_d = causal.copy()
        causal_d[..., tl:] = 99.0
        self.assertAlmostEqual(
            ebd.anti_blank_hinge_numpy(causal_d, offline, mask, token_logits=tl, duration_logits=dl, blank_index=blank),
            got, places=12,
        )
        with self.assertRaises(ValueError):
            ebd.anti_blank_hinge_numpy(causal, offline, mask, token_logits=tl, duration_logits=dl, blank_index=tl)

    def test_combined_loss_terms_identity_and_keys(self):
        rng = np.random.default_rng(303)
        tl, dl, blank = 6, 2, 5
        cfg = _tiny_cfg(token_logits=tl, duration_logits=dl, blank_index=blank)
        cfg["loss"].update(lambda_token_kl=2.0, lambda_dur_kl=3.0, lambda_anti_blank=4.0,
                           temperature=1.5, rescale_t_squared=True)
        shape = (2, 3, 4, tl + dl)
        teacher = rng.standard_normal(shape)
        causal = rng.standard_normal(shape)
        offline = rng.standard_normal(shape)
        path_mask = rng.random(shape[:3]) < 0.4
        emit_mask = rng.random(shape[:3]) < 0.2
        path_mask[0, 0, 0] = True
        emit_mask[0, 0, 0] = True
        task = 0.75
        terms = ebd.tdt_ebd_loss_terms_numpy(task, teacher, causal, offline, path_mask, emit_mask, cfg)
        self.assertEqual(set(terms), {"total", "task", "token_kl", "duration_kl", "anti_blank"})
        self.assertTrue(all(isinstance(v, float) and math.isfinite(v) for v in terms.values()))
        tk = ebd.token_kl_numpy(teacher, causal, path_mask, token_logits=tl, duration_logits=dl,
                                temperature=1.5, rescale_t_squared=True)
        dk = ebd.duration_kl_numpy(teacher, causal, emit_mask, token_logits=tl, duration_logits=dl,
                                   temperature=1.5, rescale_t_squared=True)
        hg = ebd.anti_blank_hinge_numpy(causal, offline, emit_mask, token_logits=tl, duration_logits=dl,
                                        blank_index=blank)
        self.assertAlmostEqual(terms["token_kl"], tk, places=12)
        self.assertAlmostEqual(terms["duration_kl"], dk, places=12)
        self.assertAlmostEqual(terms["anti_blank"], hg, places=12)
        self.assertAlmostEqual(terms["total"], task + 2.0 * tk + 3.0 * dk + 4.0 * hg, places=12)
        # Teacher, causal and offline must share shape.
        with self.assertRaises(ValueError):
            ebd.tdt_ebd_loss_terms_numpy(task, teacher, causal[:-1], offline, path_mask, emit_mask, cfg)
        with self.assertRaises(ValueError):
            ebd.tdt_ebd_loss_terms_numpy(float("nan"), teacher, causal, offline, path_mask, emit_mask, cfg)


class LoRAAndInt8Tests(unittest.TestCase):
    def test_lora_merge_matches_manual_and_unmerged_forward(self):
        rng = np.random.default_rng(8128)
        base = rng.standard_normal((5, 3))
        a = rng.standard_normal((2, 3)) * 0.1
        b = rng.standard_normal((5, 2)) * 0.1
        x = rng.standard_normal((4, 7, 3))
        bias = rng.standard_normal(5)
        alpha, rank = 6.0, 2
        expected = base + 3.0 * (b @ a)
        merged = ebd.merge_lora_numpy(base, a, b, alpha, rank)
        np.testing.assert_allclose(merged, expected, atol=1e-12, rtol=1e-12)
        unmerged = ebd.lora_linear_numpy(x, base, a, b, alpha, bias)
        np.testing.assert_allclose(unmerged, x @ expected.T + bias, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(ebd.merge_lora_numpy(base, a, np.zeros_like(b), alpha, rank), base)
        with self.assertRaises(ValueError):
            ebd.merge_lora_numpy(np.zeros((3, 4)), np.zeros((2, 4)), np.zeros((5, 2)), 4.0)
        with self.assertRaises(ValueError):
            ebd.merge_lora_numpy(np.zeros((3, 4)), np.zeros((2, 4)), np.zeros((3, 2)), float("inf"))

    def test_per_channel_symmetric_int8_quantization(self):
        rng = np.random.default_rng(17)
        weight = rng.standard_normal((5, 20)) * np.asarray([[0.1], [1.0], [10.0], [0.0], [3.0]])
        q, scale = ebd.per_channel_symmetric_int8_quantize_numpy(weight)
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(scale.dtype, np.float32)
        self.assertEqual(scale.shape, (5, 1))
        self.assertGreaterEqual(int(q.min()), -127)
        self.assertLessEqual(int(q.max()), 127)
        self.assertTrue(np.all(q[3] == 0))
        self.assertEqual(float(scale[3, 0]), 1.0)
        deq = ebd.int8_dequantize_numpy(q, scale)
        per_row_err = np.max(np.abs(deq - weight), axis=1)
        self.assertTrue(np.all(per_row_err <= scale[:, 0] / 2.0 + 1e-5))
        # Each channel has its own scale proportional to its max magnitude; zero rows use scale 1.0.
        row_max = np.max(np.abs(weight), axis=1)
        expected_scale = np.where(row_max > 0, row_max / 127.0, 1.0)
        np.testing.assert_allclose(scale[:, 0], expected_scale, rtol=1e-5, atol=1e-7)
        diag = ebd.int8_quantization_report_numpy(weight)
        self.assertEqual(diag["scheme"], "per_channel_symmetric_int8")
        self.assertEqual(diag["zero_point"], 0)
        self.assertEqual(diag["scale_shape"], [5, 1])
        self.assertEqual(diag["q_dtype"], "int8")
        self.assertLess(diag["relative_l2_error"], 0.01)
        # 3D conv weight quantizes per output channel (axis 0).
        conv_w = rng.standard_normal((4, 1, 9))
        qc, sc = ebd.per_channel_symmetric_int8_quantize_numpy(conv_w)
        self.assertEqual(qc.shape, (4, 1, 9))
        self.assertEqual(sc.shape, (4, 1, 1))
        with self.assertRaises(ValueError):
            ebd.per_channel_symmetric_int8_quantize_numpy(weight, qmax=128)
        with self.assertRaises(ValueError):
            ebd.per_channel_symmetric_int8_quantize_numpy(np.zeros((0, 3)))

    def test_export_plan_is_honest_and_contains_int8_plan(self):
        plan = ebd.build_export_plan(ebd.DEFAULT_CONFIG)
        self.assertIn("plan_only", plan["status"])
        self.assertTrue(plan["zero_extra_params_after_merge"])
        steps = {step["step"]: step for step in plan["planned_sequence"]}
        for name in ("merge_lora", "fold_bn_unfold_affine", "quantize_per_channel_symmetric_int8",
                     "export_cache_aware_onnx", "save_merged_nemo", "parity_and_benchmark"):
            self.assertIn(name, steps)
            self.assertFalse(steps[name]["implemented_on_cloud"])
        self.assertNotIn("spec", steps["quantize_per_channel_symmetric_int8"])
        self.assertEqual(plan["int8_spec"]["scheme"], "per_channel_symmetric_int8")
        self.assertEqual(plan["int8_spec"]["qmax"], 127)
        self.assertEqual(plan["int8_spec"]["zero_point"], 0)
        self.assertTrue(plan["int8_spec"]["symmetric"])
        self.assertTrue(plan["int8_spec"]["per_channel"])


class FenceTests(unittest.TestCase):
    def test_missing_authorization_always_dry_run(self):
        for cuda in (False, True):
            for pilot in (False, True):
                decision = ebd.decide_execution(
                    authorize_cloud_gpu=False, cuda_available=cuda, pilot=pilot, pilot_steps=150
                )
                self.assertEqual(decision["mode"], "dry_run")
                self.assertFalse(decision["allowed"])
                self.assertFalse(decision["training_performed"])
                self.assertEqual(decision["reason"], "missing_explicit_authorize_cloud_gpu")

    def test_authorized_without_cuda_refused(self):
        decision = ebd.decide_execution(
            authorize_cloud_gpu=True, cuda_available=False, pilot=True, pilot_steps=150
        )
        self.assertEqual(decision["mode"], "refused")
        self.assertFalse(decision["allowed"])
        self.assertFalse(decision["training_performed"])
        self.assertEqual(decision["reason"], "cuda_unavailable")

    def test_authorized_cuda_without_pilot_refused(self):
        decision = ebd.decide_execution(
            authorize_cloud_gpu=True, cuda_available=True, pilot=False, pilot_steps=150
        )
        self.assertEqual(decision["mode"], "refused")
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["reason"], "pilot_mode_required_full_training_not_implemented")

    def test_pilot_steps_enforced_in_decision(self):
        for steps in (99, 201, None, "150", 150.0):
            decision = ebd.decide_execution(
                authorize_cloud_gpu=True, cuda_available=True, pilot=True, pilot_steps=steps
            )
            self.assertEqual(decision["mode"], "refused")
            self.assertFalse(decision["allowed"])
            self.assertEqual(decision["reason"], "invalid_pilot_steps")
        for steps in (100, 150, 200):
            decision = ebd.decide_execution(
                authorize_cloud_gpu=True, cuda_available=True, pilot=True, pilot_steps=steps
            )
            self.assertEqual(decision["mode"], "cloud_gpu_pilot")
            self.assertTrue(decision["allowed"])
            self.assertFalse(decision["training_performed"])
            self.assertEqual(decision["pilot_steps"], steps)

    def test_assert_fence_raises_permission_errors(self):
        with self.assertRaises(ebd.CloudGpuFenceError):
            ebd.assert_cloud_gpu_execution_allowed(authorize_cloud_gpu=False, cuda_available=True)
        with self.assertRaises(ebd.CloudGpuFenceError):
            ebd.assert_cloud_gpu_execution_allowed(authorize_cloud_gpu=False, cuda_available=False)
        self.assertTrue(issubclass(ebd.CloudGpuFenceError, PermissionError))
        with self.assertRaises(ebd.CloudGpuFenceError):
            ebd.assert_cloud_gpu_execution_allowed(authorize_cloud_gpu=True, cuda_available=False)
        self.assertIsNone(
            ebd.assert_cloud_gpu_execution_allowed(authorize_cloud_gpu=True, cuda_available=True)
        )

    def test_run_gpu_pilot_refuses_before_side_effects_and_hits_nemo_boundary(self):
        cfg = _default_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pilot_out"
            with self.assertRaises(ebd.CloudGpuFenceError):
                ebd.run_gpu_pilot(cfg, authorize_cloud_gpu=False, cuda_available=True,
                                  pilot_steps=150, output_dir=out)
            self.assertFalse(out.exists())
            with self.assertRaises(ebd.CloudGpuFenceError):
                ebd.run_gpu_pilot(cfg, authorize_cloud_gpu=True, cuda_available=False,
                                  pilot_steps=150, output_dir=out)
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                ebd.run_gpu_pilot(cfg, authorize_cloud_gpu=True, cuda_available=True,
                                  pilot_steps=99, output_dir=out)
            self.assertFalse(out.exists())
            with self.assertRaises(ebd.NeMoIntegrationRequired) as ctx:
                ebd.run_gpu_pilot(cfg, authorize_cloud_gpu=True, cuda_available=True,
                                  pilot_steps=130, output_dir=out, usd_per_hour=2.5)
            self.assertIn("nemo_pilot_step_hook", ctx.exception.missing)
            manifest_path = out / "pilot_plan.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertFalse(manifest["training_performed"])
            self.assertEqual(manifest["pilot_steps"], 130)
            self.assertEqual(manifest["anneal_steps"], 26)
            self.assertEqual(manifest["cost_inputs"]["usd_per_hour"], 2.5)
            self.assertFalse(manifest["cost_inputs"]["cost_promised"])
            self.assertIn("nemo_pilot_step_hook", manifest["missing_nemo_hooks"])
            self.assertIn("nemo_merge_and_onnx_export", manifest["missing_nemo_hooks"])
            self.assertFalse((out / "metrics.jsonl").exists())
            self.assertFalse((out / "pilot_summary.json").exists())

    def test_cli_without_authorization_never_probes_cuda(self):
        def boom():
            raise AssertionError("CUDA must not be probed without --authorize-cloud-gpu")

        for argv in (["--dry-run"], [], ["--pilot"], ["--pilot", "--pilot-steps", "120"]):
            with self.subTest(argv=argv):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = ebd.main(argv, cuda_probe=boom)
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["mode"], "dry_run")
                self.assertFalse(payload["training_performed"])
                self.assertFalse(payload["cuda_used"])
                expected_reason = "dry_run_requested" if "--dry-run" in argv else "missing_explicit_authorize_cloud_gpu"
                self.assertEqual(payload["cli"]["execution_reason"], expected_reason)
                self.assertFalse(payload["cli"]["authorize_cloud_gpu_flag"])

    def test_cli_authorized_without_cuda_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = ebd.main(
                    ["--pilot", "--authorize-cloud-gpu", "--pilot-steps", "150", "--output-dir", str(out)],
                    cuda_probe=lambda: False,
                )
            self.assertEqual(rc, 2)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "refused")
            self.assertEqual(payload["mode"], "refused")
            self.assertEqual(payload["reason"], "cuda_unavailable")
            self.assertFalse(payload["training_performed"])
            self.assertFalse(out.exists())

    def test_cli_authorized_cuda_hits_nemo_boundary_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = ebd.main(
                    ["--pilot", "--authorize-cloud-gpu", "--pilot-steps", "100", "--output-dir", str(out)],
                    cuda_probe=lambda: True,
                )
            self.assertEqual(rc, 3)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "blocked_requires_nemo")
            self.assertFalse(payload["training_performed"])
            self.assertEqual(payload["pilot_steps"], 100)
            self.assertIn("nemo_pilot_step_hook", payload["missing"])
            self.assertTrue((out / "pilot_plan.json").is_file())
            self.assertFalse((out / "metrics.jsonl").exists())

    def test_cli_authorized_cuda_without_pilot_refuses(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ebd.main(["--authorize-cloud-gpu"], cuda_probe=lambda: True)
        self.assertEqual(rc, 2)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "refused")
        self.assertEqual(payload["reason"], "pilot_mode_required_full_training_not_implemented")
        self.assertFalse(payload["training_performed"])


class PilotMetricsTests(unittest.TestCase):
    def _synthetic_rows(self, n=10, samples=4.0, audio=40.0, step_seconds=1.0,
                        beta_fn=None, blank_causal_fn=None, blank_offline=0.1, vram=12 * 1024 ** 3):
        rows = []
        beta_fn = beta_fn or (lambda i: max(0.0, 1.0 - i / 4.0))
        blank_causal_fn = blank_causal_fn or (lambda i, b: 0.12)
        for i in range(n):
            rows.append({
                "step": i + 1,
                "beta": float(beta_fn(i)),
                "elapsed_seconds": (i + 1) * step_seconds,
                "samples": samples,
                "audio_seconds": audio,
                "blank_rate_causal": float(blank_causal_fn(i, beta_fn(i))),
                "blank_rate_offline": float(blank_offline),
                "peak_vram_bytes": vram,
                "losses": {"total": 1.0},
            })
        return rows

    def test_pilot_recorder_validation(self):
        rec = ebd.PilotRecorder()
        row = rec.record(step=1, beta=1.0, elapsed_seconds=0.5, samples=2, audio_seconds=20.0,
                         blank_rate_causal=0.1, blank_rate_offline=0.08, peak_vram_bytes=1024,
                         losses={"total": 1.5})
        self.assertEqual(row["step"], 1)
        self.assertEqual(row["losses"], {"total": 1.5})
        rec.record(step=2, beta=0.0, elapsed_seconds=1.0, samples=2, audio_seconds=20.0,
                   blank_rate_causal=0.1, blank_rate_offline=0.08)
        with self.assertRaises(ValueError):
            rec.record(step=2, beta=0.0, elapsed_seconds=1.5, samples=2, audio_seconds=20.0,
                       blank_rate_causal=0.1, blank_rate_offline=0.08)
        with self.assertRaises(ValueError):
            rec.record(step=3, beta=1.2, elapsed_seconds=1.5, samples=2, audio_seconds=20.0,
                       blank_rate_causal=0.1, blank_rate_offline=0.08)
        with self.assertRaises(ValueError):
            rec.record(step=3, beta=0.5, elapsed_seconds=0.2, samples=2, audio_seconds=20.0,
                       blank_rate_causal=0.1, blank_rate_offline=0.08)
        with self.assertRaises(ValueError):
            rec.record(step=3, beta=0.5, elapsed_seconds=1.5, samples=2, audio_seconds=20.0,
                       blank_rate_causal=1.2, blank_rate_offline=0.08)
        with self.assertRaises(ValueError):
            rec.record(step=3, beta=0.5, elapsed_seconds=1.5, samples=2, audio_seconds=0.0,
                       blank_rate_causal=0.1, blank_rate_offline=0.08)

    def test_summarize_pilot_throughput_vram_and_cost_projection(self):
        rows = self._synthetic_rows(n=10, samples=4.0, audio=40.0, step_seconds=1.0)
        summary = ebd.summarize_pilot(rows, pilot_steps=10, usd_per_hour=2.0,
                                      target_audio_hours=(200.0, 960.0))
        self.assertEqual(summary["basis"], "derived_from_pilot_measurements_not_a_quote")
        self.assertEqual(summary["steps_completed"], 10)
        self.assertEqual(summary["steps_planned"], 10)
        self.assertEqual(summary["wall_seconds"], 10.0)
        self.assertEqual(summary["total_samples"], 40.0)
        self.assertEqual(summary["total_audio_seconds"], 400.0)
        self.assertAlmostEqual(summary["samples_per_second"], 4.0, places=12)
        self.assertAlmostEqual(summary["audio_seconds_per_wall_second"], 40.0, places=12)
        self.assertAlmostEqual(summary["audio_hours_per_wall_hour"], 40.0, places=12)
        self.assertAlmostEqual(summary["wall_seconds_per_audio_hour"], 90.0, places=12)
        self.assertEqual(summary["peak_vram_bytes"], 12 * 1024 ** 3)
        self.assertAlmostEqual(summary["peak_vram_gib"], 12.0, places=12)
        self.assertIsNone(summary["vram_headroom"]["peak_vram_fraction"])
        self.assertIsNone(summary["vram_headroom"]["pressure_warn"])
        ample = ebd.summarize_pilot(rows, total_vram_bytes=16 * 1024 ** 3)
        self.assertAlmostEqual(ample["vram_headroom"]["peak_vram_fraction"], 0.75, places=12)
        self.assertFalse(ample["vram_headroom"]["pressure_warn"])
        tight = ebd.summarize_pilot(rows, total_vram_bytes=12 * 1024 ** 3)
        self.assertAlmostEqual(tight["vram_headroom"]["peak_vram_fraction"], 1.0, places=12)
        self.assertTrue(tight["vram_headroom"]["pressure_warn"])
        targets = {t["target_audio_hours"]: t for t in summary["cost_projection"]["targets"]}
        self.assertAlmostEqual(targets[200.0]["projected_wall_hours"], 5.0, places=12)
        self.assertAlmostEqual(targets[200.0]["projected_cost_usd"], 10.0, places=12)
        self.assertAlmostEqual(targets[960.0]["projected_wall_hours"], 24.0, places=12)
        self.assertAlmostEqual(targets[960.0]["projected_cost_usd"], 48.0, places=12)
        # No usd_per_hour -> no dollar figure is invented.
        no_rate = ebd.summarize_pilot(rows, pilot_steps=10, usd_per_hour=None)
        self.assertIsNone(no_rate["cost_projection"]["usd_per_hour"])
        for target in no_rate["cost_projection"]["targets"]:
            self.assertIsNone(target["projected_cost_usd"])
            self.assertAlmostEqual(target["projected_wall_hours"], 5.0 if target["target_audio_hours"] == 200.0 else 24.0)
        self.assertIn("No cost is quoted", no_rate["cost_projection"]["note"])
        no_vram = [dict(r, peak_vram_bytes=None) for r in rows]
        self.assertIsNone(ebd.summarize_pilot(no_vram)["peak_vram_bytes"])
        with self.assertRaises(ValueError):
            ebd.summarize_pilot([])
        with self.assertRaises(ValueError):
            ebd.summarize_pilot(rows, usd_per_hour=-1.0)
        with self.assertRaises(ValueError):
            ebd.summarize_pilot(rows, target_audio_hours=())

    def test_blank_stability_bins_jumps_and_collapse(self):
        def betas(i):
            vals = [1.0, 0.85, 0.6, 0.55, 0.3, 0.1, 0.0, 0.0]
            return vals[i]
        # Stable: constant causal/offline blank rate.
        stable_rows = self._synthetic_rows(n=8, beta_fn=betas, blank_causal_fn=lambda i, b: 0.1)
        stable = ebd.summarize_pilot(stable_rows, blank_jump_warn=0.10, blank_rate_collapse_threshold=0.80)
        self.assertTrue(stable["blank_stability"]["stable"])
        self.assertEqual(stable["blank_stability"]["warnings"], [])
        self.assertFalse(stable["blank_stability"]["collapse_detected"])
        self.assertFalse(stable["blank_stability"]["jump_warn"])
        self.assertTrue(stable["beta"]["nonincreasing"])
        self.assertEqual([b["bin"] for b in stable["blank_stability"]["bins"]], [
            "beta_[0.75,1.00]", "beta_[0.50,0.75)", "beta_[0.25,0.50)", "beta_(0.00,0.25)", "beta_0.00",
        ])
        self.assertEqual(sum(b["count"] for b in stable["blank_stability"]["bins"]), 8)
        # Offline blank rate is tracked separately.
        self.assertEqual(stable["blank_stability"]["offline_blank_rate_max"], 0.1)
        # Unstable: blank rate climbs with annealing; collapse + jump warnings fire.
        def rising(i, b):
            return {1.0: 0.10, 0.85: 0.12, 0.6: 0.30, 0.55: 0.33, 0.3: 0.60, 0.1: 0.65, 0.0: 0.82}[b]
        unstable_rows = self._synthetic_rows(n=8, beta_fn=betas, blank_causal_fn=rising)
        unstable = ebd.summarize_pilot(unstable_rows, blank_jump_warn=0.10, blank_rate_collapse_threshold=0.80)
        bs = unstable["blank_stability"]
        self.assertFalse(bs["stable"])
        self.assertTrue(bs["collapse_detected"])
        self.assertTrue(bs["jump_warn"])
        self.assertIn("blank_rate_collapse_threshold_exceeded", bs["warnings"])
        self.assertIn("beta_bin_blank_jump_exceeded", bs["warnings"])
        self.assertAlmostEqual(bs["blank_rate_max"], 0.82, places=12)
        # Bins: [0.10,0.12]->0.11, [0.30,0.33]->0.315, [0.60]->0.60, [0.65]->0.65, [0.82]->0.82;
        # adjacent bin jumps are 0.205, 0.285, 0.05, 0.17.
        self.assertAlmostEqual(bs["max_adjacent_bin_jump"], 0.285, places=12)
        self.assertGreater(bs["max_adjacent_logged_jump"], 0.15)
        self.assertAlmostEqual(bs["max_blank_rate_gap"], 0.72, places=12)

    def test_pilot_loop_synthetic_anneal_horizon_and_summary(self):
        ticks = iter(np.linspace(0.0, 15.0, 151))
        seen = []
        vram = 2 * 1024 ** 3

        def step_fn(step, beta):
            seen.append((step, beta))
            return {
                "samples": 2,
                "audio_seconds": 20.0,
                "blank_rate_causal": 0.10 + 0.05 * beta,
                "blank_rate_offline": 0.10,
                "peak_vram_bytes": vram,
                "losses": {"total": 1.0 + 0.01 * step},
            }

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pilot"
            summary = ebd.run_pilot_loop(
                pilot_steps=150,
                anneal_fraction=0.20,
                cfg=_default_cfg(),
                step_fn=step_fn,
                output_dir=out,
                usd_per_hour=2.5,
                clock=lambda: next(ticks),
                log_every=50,
                verbose=False,
            )
            self.assertEqual(len(seen), 150)
            self.assertEqual(seen[0], (1, 1.0))
            self.assertAlmostEqual(seen[29][1], 1.0 / 30.0, places=12)
            self.assertEqual(seen[30], (31, 0.0))
            self.assertEqual(seen[-1], (150, 0.0))
            betas = [b for _, b in seen]
            self.assertTrue(all(betas[i] >= betas[i + 1] - 1e-12 for i in range(len(betas) - 1)))
            self.assertEqual(summary["event"], "pilot_summary")
            self.assertEqual(summary["steps_completed"], 150)
            self.assertEqual(summary["anneal_steps"], 30)
            self.assertEqual(summary["schedule_horizon_steps"], 150)
            self.assertAlmostEqual(summary["wall_seconds"], 15.0, places=10)
            self.assertEqual(summary["total_samples"], 300.0)
            self.assertAlmostEqual(summary["total_audio_seconds"], 3000.0, places=10)
            self.assertAlmostEqual(summary["samples_per_second"], 20.0, places=10)
            self.assertAlmostEqual(summary["audio_seconds_per_wall_second"], 200.0, places=8)
            self.assertEqual(summary["peak_vram_gib"], 2.0)
            targets = {t["target_audio_hours"]: t for t in summary["cost_projection"]["targets"]}
            self.assertAlmostEqual(targets[200.0]["projected_wall_hours"], 1.0, places=10)
            self.assertAlmostEqual(targets[200.0]["projected_cost_usd"], 2.5, places=10)
            self.assertAlmostEqual(targets[960.0]["projected_wall_hours"], 4.8, places=10)
            self.assertAlmostEqual(targets[960.0]["projected_cost_usd"], 12.0, places=10)
            bins = {b["bin"]: b for b in summary["blank_stability"]["bins"]}
            self.assertEqual(bins["beta_[0.75,1.00]"]["count"], 8)
            self.assertEqual(bins["beta_0.00"]["count"], 120)
            self.assertEqual(sum(b["count"] for b in bins.values()), 150)
            self.assertTrue(summary["beta"]["nonincreasing"])
            self.assertTrue(summary["blank_stability"]["stable"])
            metrics_lines = (out / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(metrics_lines), 150)
            first = json.loads(metrics_lines[0])
            last = json.loads(metrics_lines[-1])
            self.assertEqual(first["step"], 1)
            self.assertEqual(first["beta"], 1.0)
            self.assertEqual(last["step"], 150)
            self.assertEqual(last["beta"], 0.0)
            self.assertEqual(last["losses"], {"total": 2.5})
            summary_disk = json.loads((out / "pilot_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_disk["steps_completed"], 150)
            self.assertFalse(summary_disk["cost_projection"]["targets"][0]["projected_cost_usd"] != 2.5)

    def test_pilot_loop_validation_and_no_default_price(self):
        cfg = _default_cfg()
        dummy = lambda step, beta: {  # noqa: E731
            "samples": 1, "audio_seconds": 10.0, "blank_rate_causal": 0.1, "blank_rate_offline": 0.1,
        }
        ticks = iter([0.0, 1.0, 2.0, 3.0])
        for bad in (99, 201):
            with self.assertRaises(ValueError):
                ebd.run_pilot_loop(pilot_steps=bad, anneal_fraction=0.2, cfg=cfg, step_fn=dummy,
                                   clock=lambda: next(ticks), verbose=False)
        short = ebd.run_pilot_loop(pilot_steps=100, anneal_fraction=0.2, cfg=cfg, step_fn=dummy,
                                   clock=iter(np.linspace(0.0, 10.0, 101)).__next__, verbose=False)
        self.assertIsNone(short["cost_projection"]["usd_per_hour"])
        for target in short["cost_projection"]["targets"]:
            self.assertIsNone(target["projected_cost_usd"])
        self.assertIn("No cost is quoted", short["cost_projection"]["note"])
        with self.assertRaises(KeyError):
            ebd.run_pilot_loop(
                pilot_steps=100, anneal_fraction=0.2, cfg=cfg,
                step_fn=lambda step, beta: {"samples": 1}, verbose=False,
            )


class DryRunTests(unittest.TestCase):
    def test_numpy_dry_run_is_finite_and_honest(self):
        result = ebd.numpy_dry_run(seed=7)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["mode"], "dry_run")
        self.assertEqual(result["backend"], "numpy")
        self.assertEqual(result["device"], "cpu")
        self.assertFalse(result["model_download"])
        self.assertFalse(result["training_performed"])
        self.assertFalse(result["cuda_used"])
        self.assertFalse(result["torch_required"])
        self.assertTrue(result["fenced"])
        self.assertEqual(result["fence"]["laptop_cpu_policy"], "dry_run_only")
        self.assertFalse(result["pilot"]["execution_allowed_in_dry_run"])
        self.assertTrue(100 <= result["pilot"]["steps"] <= 200)
        schedule = result["pilot"]["beta_schedule"]
        self.assertEqual(schedule["beta_at_step_0"], 1.0)
        self.assertAlmostEqual(schedule["beta_at_half_anneal"], 0.5, places=12)
        self.assertEqual(schedule["beta_at_anneal_end"], 0.0)
        self.assertTrue(schedule["monotone_nonincreasing"])
        self.assertEqual(result["bn_unfold"]["layers"], 24)
        self.assertLess(result["bn_unfold"]["max_unfold_equivalence_error"], 1e-12)
        self.assertLess(result["bn_unfold"]["max_fold_equivalence_error"], 1e-11)
        self.assertLess(result["pfta"]["max_beta1_vs_offline_error"], 1e-12)
        self.assertLess(result["pfta"]["max_beta0_vs_causal_error"], 1e-12)
        self.assertLess(result["lora_merge_max_abs_error"], 1e-12)
        self.assertEqual(result["int8"]["scheme"], "per_channel_symmetric_int8")
        self.assertEqual(result["int8"]["zero_point"], 0)
        self.assertLess(result["int8"]["relative_l2_error"], 0.01)
        self.assertEqual(set(result["losses"]), {"total", "task", "token_kl", "duration_kl", "anti_blank"})
        self.assertTrue(all(math.isfinite(v) for v in result["losses"].values()))
        self.assertEqual(result["loss_shapes"]["emitting_counts_per_row"], [2, 3])
        self.assertEqual(result["loss_shapes"]["emitting_positions"], 5)
        self.assertEqual(result["loss_shapes"]["joint_logits"], [2, 14, 4, 16])
        self.assertIn("not_nemo_tdt", result["task_loss_kind"])
        self.assertEqual(result["geometry"]["chunk_sizes_seen"], [2, 4, 7])
        self.assertEqual(result["geometry"]["left_contexts_seen"], [70, 128])
        self.assertGreater(result["geometry"]["offline_fraction_dry_sample"], 0.15)
        self.assertLess(result["geometry"]["offline_fraction_dry_sample"], 0.25)
        ids = {item["id"] for item in result["nemo_unimplemented_boundaries"]}
        self.assertIn("nemo_pilot_step_hook", ids)
        self.assertIn("nemo_bn_unfold_installer", ids)
        self.assertIn("nemo_pfta_conv_installer", ids)
        self.assertIn("nemo_merge_and_onnx_export", ids)
        self.assertIn("plan_only", result["export_plan"]["status"])
        json.dumps(result)  # must be JSON serializable
        # Pilot steps override is respected and still fenced to 100..200.
        custom = ebd.numpy_dry_run(seed=11, pilot_steps=200)
        self.assertEqual(custom["pilot"]["steps"], 200)
        self.assertEqual(custom["pilot"]["beta_schedule"]["anneal_steps"], 40)
        with self.assertRaises(ValueError):
            ebd.numpy_dry_run(pilot_steps=201)

    def test_torch_is_lazy_not_a_module_attribute(self):
        self.assertFalse(hasattr(ebd, "torch"))
        self.assertFalse(hasattr(ebd, "nn"))
        source = Path(ebd.__file__).read_text(encoding="utf-8")
        top_level_torch = [line for line in source.splitlines()
                           if (line.startswith("import torch") or line.startswith("from torch"))]
        self.assertEqual(top_level_torch, [])


@unittest.skipUnless(ebd.torch_available(), "PyTorch is not installed")
class TorchParityTests(unittest.TestCase):
    """Optional; skipped on the delivery laptop where torch is absent."""

    def test_torch_losses_match_numpy(self):
        import torch

        rng = np.random.default_rng(404)
        tl, dl, blank = 6, 2, 5
        cfg = _tiny_cfg(token_logits=tl, duration_logits=dl, blank_index=blank)
        cfg["loss"].update(lambda_token_kl=1.5, lambda_dur_kl=0.5, lambda_anti_blank=2.0,
                           temperature=1.2, rescale_t_squared=True)
        shape = (2, 3, 4, tl + dl)
        teacher = rng.standard_normal(shape)
        causal = rng.standard_normal(shape)
        offline = rng.standard_normal(shape)
        path_mask = rng.random(shape[:3]) < 0.5
        emit_mask = rng.random(shape[:3]) < 0.3
        path_mask[0, 0, 0] = True
        emit_mask[0, 0, 0] = True
        task = 0.5
        np_terms = ebd.tdt_ebd_loss_terms_numpy(task, teacher, causal, offline, path_mask, emit_mask, cfg)
        t_total, t_terms = ebd.tdt_ebd_loss_terms_torch(
            torch.tensor(task), torch.tensor(teacher, dtype=torch.float64),
            torch.tensor(causal, dtype=torch.float64, requires_grad=True),
            torch.tensor(offline, dtype=torch.float64),
            torch.tensor(path_mask), torch.tensor(emit_mask), cfg,
        )
        for key in ("total", "task", "token_kl", "duration_kl", "anti_blank"):
            self.assertAlmostEqual(float(t_terms[key]), np_terms[key], places=5)
        t_total.backward()
        self.assertIsNotNone(t_total)
        # PFTA conv parity with NumPy.
        x = torch.tensor(rng.standard_normal((2, 3, 23)), dtype=torch.float64)
        w = torch.tensor(rng.standard_normal((3, 1, 9)) * 0.2, dtype=torch.float64)
        b = torch.tensor(rng.standard_normal(3) * 0.1, dtype=torch.float64)
        for beta in (1.0, 0.5, 0.0):
            for q in (2, 4, 7):
                got = ebd.pfta_dynamic_chunk_depthwise_conv1d_torch(x, w, b, q, beta).numpy()
                expected = ebd.pfta_dwconv_numpy(x.numpy(), w.numpy(), b.numpy(),
                                                  chunk_size=q, beta=beta, mode="dynamic")
                np.testing.assert_allclose(got, expected, atol=1e-9, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
