"""Pure numpy/Python tests for Exp 2A tail pads and Exp 2B conv-pad schedules.

No ORT session, model file, dataset, heavy lock or network is touched.  The tests
cover exact raw-log-mel/dB statistics, deterministic pad endpoints/shapes, real-frame
replay coverage (including blank preservation), and the saved-activation MSE gate.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp2a_tailpad as e2a  # noqa: E402
from experiments import exp2b_pad_zoo as e2b  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402


class NoiseFloorAndTailPadTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261223)
        quiet = rng.normal(-24.0, 0.2, size=(128, 12)).astype(np.float32)
        speech = rng.normal(-2.0, 0.5, size=(128, 20)).astype(np.float32)
        self.raw = np.ascontiguousarray(np.concatenate([quiet, speech], axis=1))

    def test_broadband_energy_db_constant_empty_and_extreme(self):
        x = np.full((128, 3), math.log(2.0), dtype=np.float32)
        got = e2a.broadband_energy_db(x)
        expected = e2a.DB_PER_NAT * float(np.float32(math.log(2.0)))
        np.testing.assert_allclose(got, np.full(3, expected), rtol=0, atol=2e-12)
        self.assertEqual(e2a.broadband_energy_db(np.zeros((128, 0), dtype=np.float32)).shape, (0,))
        extreme = np.concatenate([np.full((128, 1), -1e30, dtype=np.float32),
                                  np.full((128, 1), 1e30, dtype=np.float32)], axis=1)
        ext_db = e2a.broadband_energy_db(extreme)
        self.assertTrue(np.isfinite(ext_db).all())

    def test_noise_floor_exact_selection_and_db_conversion(self):
        # 25th percentile of [-30,-20,-10,0,10] dB-like log values is -20,
        # selecting frames 0 and 1; their raw per-bin average is exactly -25.
        vals = np.array([-30, -20, -10, 0, 10], dtype=np.float32)
        raw = np.repeat(vals[None, :], 128, axis=0)
        stats = e2a.measure_noise_floor(raw, percentile=25.0)
        self.assertEqual(stats["selected_frames"].tolist(), [0, 1])
        self.assertEqual(stats["selected_count"], 2)
        self.assertEqual(stats["frame_count"], 5)
        self.assertEqual(stats["threshold_db"], float(e2a.DB_PER_NAT * -20.0))
        np.testing.assert_array_equal(stats["floor_raw"], np.full(128, -25.0, dtype=np.float32))
        np.testing.assert_allclose(stats["floor_db"], e2a.DB_PER_NAT * stats["floor_raw"].astype(np.float64),
                                   rtol=0, atol=2e-12)
        self.assertTrue(np.isfinite(stats["floor_db"]).all())

    def test_noise_floor_is_per_mel_bin_not_scalar(self):
        raw = np.repeat(np.array([-30, -20, -5, 0], dtype=np.float32)[None, :], 128, axis=0)
        raw[:, 0] += np.arange(128, dtype=np.float32) * 0.01
        raw[:, 1] -= np.arange(128, dtype=np.float32) * 0.02
        stats = e2a.measure_noise_floor(raw, percentile=50.0)
        expected = raw[:, :2].astype(np.float64).mean(axis=1).astype(np.float32)
        np.testing.assert_array_equal(stats["floor_raw"], expected)
        self.assertEqual(stats["floor_raw"].shape, (128,))
        self.assertGreater(int(np.count_nonzero(np.diff(stats["floor_raw"]))), 0)

    def test_noise_floor_is_causal_prefix_invariant(self):
        full = e2a.measure_noise_floor(self.raw)
        prefix = e2a.measure_noise_floor(self.raw[:, :17])
        again = e2a.measure_noise_floor(self.raw[:, :17].copy())
        self.assertEqual(prefix["floor_raw"].tobytes(), again["floor_raw"].tobytes())
        self.assertNotEqual(prefix["floor_raw"].tobytes(), full["floor_raw"].tobytes())

    def test_floor_const_shape_dtype_finite_and_reproducible(self):
        for p in (4, 8, 16, 24):
            a, sa = e2a.floor_const_pad(self.raw, p)
            b, sb = e2a.floor_const_pad(self.raw.copy(), p)
            self.assertEqual((a.shape, a.dtype), ((128, 8 * p), np.float32))
            self.assertTrue(a.flags.c_contiguous)
            self.assertTrue(np.isfinite(a).all())
            self.assertEqual(a.tobytes(), b.tobytes())
            self.assertEqual(sa["floor_raw"].tobytes(), sb["floor_raw"].tobytes())
            np.testing.assert_array_equal(a, np.repeat(sa["floor_raw"][:, None], 8 * p, axis=1))
            self.assertEqual(sa["pad_encoder_frames"], p)
            self.assertEqual(sa["pad_mel_frames"], 8 * p)

    def test_exp_fade_exact_endpoints_curve_tau_and_reproducibility(self):
        for p in (8, 16):
            pad, stats = e2a.exp_fade_pad(self.raw, p)
            pad2, stats2 = e2a.exp_fade_pad(self.raw, p)
            self.assertEqual((pad.shape, pad.dtype), ((128, 8 * p), np.float32))
            self.assertTrue(np.isfinite(pad).all())
            np.testing.assert_array_equal(pad[:, 0], self.raw[:, -1])
            np.testing.assert_array_equal(pad[:, -1], stats["floor_raw"])
            self.assertEqual(stats["tau_frames"], 8 * p / 3.0)
            self.assertEqual(stats["tau_encoder_frames"], p / 3.0)
            self.assertEqual(stats["fade_weights"].shape, (8 * p,))
            self.assertEqual(stats["fade_weights"][0], 1.0)
            self.assertEqual(stats["fade_weights"][-1], 0.0)
            self.assertTrue(np.all(np.diff(stats["fade_weights"]) < 0.0))
            self.assertEqual(pad.tobytes(), pad2.tobytes())
            self.assertEqual(stats["floor_raw"].tobytes(), stats2["floor_raw"].tobytes())

    def test_exp_fade_all_constant_has_no_nans(self):
        raw = np.full((128, 20), -17.0, dtype=np.float32)
        pad, stats = e2a.exp_fade_pad(raw, 8)
        self.assertTrue(np.isfinite(pad).all())
        np.testing.assert_array_equal(pad, np.full((128, 8 * 8), -17.0, dtype=np.float32))
        self.assertEqual(stats["selected_count"], 20)

    def test_normalized_zero_pad_and_raw_domain_guard(self):
        for p in (8, 16):
            z = e2a.normalized_zero_pad(p)
            self.assertEqual((z.shape, z.dtype), ((128, 8 * p), np.float32))
            self.assertEqual(int(np.count_nonzero(z)), 0)
        with self.assertRaisesRegex(ValueError, "after preview normalization"):
            e2a.build_raw_tail_pad(self.raw, "norm_zero", 8)

    def test_pad_input_validation(self):
        with self.assertRaises(ValueError):
            e2a.floor_const_pad(self.raw, 0)
        with self.assertRaises(ValueError):
            e2a.exp_fade_pad(self.raw, 1)
        with self.assertRaises(ValueError):
            e2a.exp_fade_pad(self.raw, 8, tau_frames=0)
        with self.assertRaises(ValueError):
            e2a.measure_noise_floor(self.raw, percentile=101)
        bad = self.raw.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            e2a.measure_noise_floor(bad)
        with self.assertRaises(ValueError):
            e2a.measure_noise_floor(np.zeros((64, 4), dtype=np.float32))

    def test_floor_summary_is_json_safe_exact_and_hashed(self):
        stats = e2a.measure_noise_floor(self.raw)
        slim = e2a.floor_stats_summary(stats)
        full = e2a.floor_stats_summary(stats, include_bins=True)
        self.assertEqual(len(full["floor_db_by_bin"]), 128)
        self.assertEqual(len(full["floor_raw_sha256"]), 64)
        self.assertEqual(slim["floor_raw_sha256"], full["floor_raw_sha256"])
        self.assertNotIn("floor_db_by_bin", slim)
        json.dumps(full, allow_nan=False)
        self.assertEqual(full["selected_count"], len(full["selected_frames"]))

    def test_preregistered_pad_grid(self):
        grid = e2a.pad_grid()
        self.assertEqual(len(grid), 9)  # one control + 4 + 2 + 2 variants
        self.assertEqual(grid[0], {"variant": "unpadded_mean", "kind": "none", "P": 0,
                                   "domain": "none", "halo": "mean"})
        self.assertEqual([v["P"] for v in grid if v["kind"] == "floor_const"], [4, 8, 16, 24])
        self.assertEqual([v["P"] for v in grid if v["kind"] == "exp_fade"], [8, 16])
        self.assertTrue(all(v["domain"] == "normalized" for v in grid if v["kind"] == "norm_zero"))


class ProbeReplayScheduleTests(unittest.TestCase):
    @staticmethod
    def tok(frame, horizon, token, piece="▁x"):
        return {"frame": frame, "horizon": horizon, "token": token, "piece": piece}

    def ticks(self):
        return [
            {"kind": "warmup_probe", "spine_s": 0, "tick_E": 10, "real_E": 10,
             "padded_E": 26, "a_min": 6, "rows_emitted": 4, "spine_pieces": [],
             "tokens": [self.tok(0, 9, 10, "▁old"), self.tok(1, 8, 11, "▁one")]},
            {"kind": "warmup_probe", "spine_s": 0, "tick_E": 14, "real_E": 14,
             "padded_E": 30, "a_min": 6, "rows_emitted": 8, "spine_pieces": [],
             "tokens": [self.tok(0, 13, 12, "▁new"), self.tok(1, 12, 13, "▁two"),
                        self.tok(4, 9, 14, "▁four")]},
        ]

    def chunks(self):
        return [{"tokens": [self.tok(0, 24, 99, "▁spine"), self.tok(2, 24, 98, "▁covered"),
                            self.tok(8, 24, 97, "▁tail")]}]

    def test_latest_coverage_replaces_tokens_and_preserves_covered_blanks(self):
        got = e2a.replay_tokens_at_horizon(self.ticks(), self.chunks(), 6, total_frames=10)
        # Latest tick covers real frames 0..7.  Frame 2 is covered with zero probe
        # tokens, so its spine token 98 must NOT silently repair the blank.
        self.assertEqual([t["token"] for t in got], [12, 13, 14, 97])
        self.assertEqual([t["frame"] for t in got], [0, 1, 4, 8])

    def test_higher_horizon_uncovered_frames_fall_back_to_spine(self):
        got = e2a.replay_tokens_at_horizon(self.ticks(), self.chunks(), 12, total_frames=10)
        # Only frames 0..1 have horizon >=12 in the latest tick; all other frames
        # are uncovered and use spine (or no tokens if the spine has none there).
        self.assertEqual([t["token"] for t in got], [12, 13, 98, 97])

    def test_synthetic_padded_rows_never_enter_coverage(self):
        ticks = [dict(self.ticks()[0])]
        cov = e2a.coverage_schedule(ticks, 6)
        self.assertEqual(sorted(cov), [0, 1, 2, 3])
        self.assertNotIn(4, cov)
        self.assertNotIn(25, cov)
        got = e2a.replay_tokens_at_horizon(ticks, self.chunks(), 6, total_frames=26)
        self.assertTrue(all(int(t["frame"]) < 10 for t in got))

    def test_display_snapshot_horizon_filter_and_commit_prefix(self):
        tick = dict(self.ticks()[0])
        tick["spine_pieces"] = ["▁committed"]
        self.assertIn("committed", e2a.display_snapshot(tick, 6))
        self.assertIn("old", e2a.display_snapshot(tick, 6))
        self.assertNotIn("one", e2a.display_snapshot(tick, 9))

    def test_blank_collapse_punctuation_and_replay_metrics(self):
        probes = []
        for i in range(3):
            probes.append({"kind": "steady_probe", "spine_s": i * 4, "tick_E": 28, "real_E": 28,
                           "a_min": 6, "rows_emitted": 22, "n_tokens": 0, "speech_active": True,
                           "tokens": [], "spine_pieces": []})
        row = {"ref": "", "T_expected": 30, "ticks": probes, "chunks": [], "committed_ids": [],
               "committed_text": "", "wall_s": 0.0}
        e2a.analyze_probe_row(row)
        self.assertEqual(row["collapse_blank_metrics"]["speech_active_blank_probe_ticks"], 3)
        self.assertEqual(row["collapse_blank_metrics"]["max_speech_active_blank_run"], 3)
        self.assertEqual(row["collapse_blank_metrics"]["probe_collapse_count"], 1)
        self.assertEqual(row["collapse_blank_metrics"]["empty_replay_h6_count"], 1)
        self.assertIn("6", row["probe_replay_by_h"])


class HiddenDiagnosticTests(unittest.TestCase):
    def test_probe_whole_cosine_rel_l2_and_zero_norm(self):
        whole = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        same = e2a.hidden_cosine_rel_l2(whole, whole)
        self.assertEqual(same["n_rows"], 3)
        self.assertAlmostEqual(same["cosine_mean"], 1.0)
        self.assertAlmostEqual(same["rel_l2_mean"], 0.0)
        probe = whole.copy()
        probe[0, 0] = 2.0  # same direction, 1.0 relative-L2 on this row
        got = e2a.hidden_cosine_rel_l2(probe, whole)
        self.assertAlmostEqual(got["cosine_mean"], 1.0)
        self.assertAlmostEqual(got["rel_l2_mean"], 1.0 / 3.0)
        pooled = e2a._pool_hidden_metrics([same, got])
        self.assertEqual(pooled["n_rows"], 6)
        self.assertAlmostEqual(pooled["rel_l2_mean"], 1.0 / 6.0)
        with self.assertRaises(ValueError):
            e2a.hidden_cosine_rel_l2(whole[:1], whole[:2])


class TailPadProbeAdapterTests(unittest.TestCase):
    def test_probe_widens_dynamic_E_but_decodes_only_real_rows(self):
        """No-ORT fake graph: P changes runner E, never token horizon or TDT rows."""
        E, P = 18, 16
        padded_E = E + P
        raw = np.random.default_rng(4).normal(-10, 1, size=(128, 8 * E)).astype(np.float32)
        real_norm = np.random.default_rng(5).normal(size=(128, 8 * E)).astype(np.float32)
        engine = object.__new__(e2a.TailPadEngine)
        engine.pad_kind = "floor_const"
        engine.pad_frames = P
        engine.halo_mode = "mean"
        engine.floor_percentile = 5.0
        engine._raw_current = raw
        engine.whole_frames = None
        engine.a_min = 6
        engine.committed_pieces = []
        engine.ticks = []
        engine.norm = e2a.se.RunningNormalizer()
        engine.norm._pending = raw[:, -8:].copy()
        pending_before = engine.norm._pending.tobytes()
        engine._mel_window_for_tick = lambda s, e, end: (real_norm, 8, True)
        engine._restore_spine_encoder = lambda: None
        engine._restore_spine_tdt = lambda: None

        class FakeEncoder:
            def __init__(self):
                self.core_q = 16
                self.lookahead = 24
                self.conv_halo = "none"
                self.during_lookahead = None
                self.fork_n_mel = None

            def set_chunk_halo_policy(self, fn):
                self.policy = fn

            def run_tick_captured(self, t_expected):
                self.during_lookahead = self.lookahead
                e = self.fork_n_mel // 8
                ch = SimpleNamespace(T_new=e, emitted_before=0, conv_halo_scale=1.0, enc_s=0.0)
                return ch, np.zeros((e, 1024), dtype=np.float32)

        fake_enc = FakeEncoder()
        engine.enc = fake_enc

        def fork(mel, mel_start, n_mel, s):
            self.assertEqual(mel.shape, (128, 8 * padded_E))
            # The real normalized prefix must remain bit-identical after padding.
            self.assertEqual(mel[:, :8 * E].tobytes(), real_norm.tobytes())
            self.assertEqual(mel_start, 0)
            self.assertEqual(s, 0)
            fake_enc.fork_n_mel = n_mel

        engine._fork_encoder = fork

        class FakeTDT:
            def __init__(self):
                self.rows = None

            def feed(self, frames):
                self.rows = int(frames.shape[0])
                return [{"frame": 0, "token": 7, "piece": "▁real", "t_s": 0.08}]

        fake_tdt = FakeTDT()
        engine.tdt = fake_tdt
        tick = engine._probe_tick(0, E, "warmup_probe")
        self.assertEqual(fake_enc.fork_n_mel, 8 * padded_E)
        self.assertEqual(fake_enc.during_lookahead, padded_E - 16)
        self.assertEqual(fake_enc.lookahead, 24)  # restored before any commit
        self.assertEqual(fake_tdt.rows, E - 6)
        self.assertEqual(tick["real_E"], E)
        self.assertEqual(tick["padded_E"], padded_E)
        self.assertEqual(tick["synthetic_rows_decoded"], 0)
        self.assertEqual(tick["tokens"][0]["horizon"], E - 1)  # not padded_E-1
        self.assertEqual(tick["preview_frames"], 8)
        self.assertTrue(tick["preview_blend"])
        self.assertEqual(engine.norm.count, 0)
        self.assertEqual(engine.norm._pending.tobytes(), pending_before)
        self.assertIsNotNone(tick["noise_floor"])


class ConvRightPadTests(unittest.TestCase):
    def setUp(self):
        self.u = np.array([[1, 2, 3, 4, 5], [10, 20, 30, 40, 50]], dtype=np.float32)

    def test_zero_mean_reflect_exact_shapes_and_values(self):
        z = e2b.make_conv_right_pad(self.u, "zero_pad")
        np.testing.assert_array_equal(z, np.zeros((2, 4), dtype=np.float32))
        m = e2b.make_conv_right_pad(self.u, "window_mean")
        np.testing.assert_array_equal(m, np.array([[3, 3, 3, 3], [30, 30, 30, 30]], dtype=np.float32))
        r = e2b.make_conv_right_pad(self.u, "reflect_pad")
        np.testing.assert_array_equal(r, np.array([[5, 4, 3, 2], [50, 40, 30, 20]], dtype=np.float32))
        for a in (z, m, r):
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(a.flags.c_contiguous)

    def test_damped_repeat_exact_alpha_schedule(self):
        got = e2b.make_conv_right_pad(self.u, "damped_repeat")
        expected0 = np.array([0.75, 0.50, 0.25, 0.0]) * 5.0 + (1.0 - np.array([0.75, 0.50, 0.25, 0.0])) * 3.0
        expected1 = np.array([0.75, 0.50, 0.25, 0.0]) * 50.0 + (1.0 - np.array([0.75, 0.50, 0.25, 0.0])) * 30.0
        np.testing.assert_array_equal(got[0], expected0.astype(np.float32))
        np.testing.assert_array_equal(got[1], expected1.astype(np.float32))
        np.testing.assert_array_equal(got[:, -1], np.array([3, 30], dtype=np.float32))

    def test_layer_and_hybrid_numpy_pad_is_mean_but_runtime_remains_blocked(self):
        expected = e2b.make_conv_right_pad(self.u, "window_mean")
        for name in ("halo_mask_tail4_l18_23", "halo_l0_5", "halo_l6_11", "halo_l0_11"):
            np.testing.assert_array_equal(e2b.make_conv_right_pad(self.u, name), expected)

    def test_conv_pad_validation_and_reproducibility(self):
        with self.assertRaises(ValueError):
            e2b.make_conv_right_pad(np.zeros((2, 3), dtype=np.float32), "zero_pad")
        bad = self.u.copy()
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            e2b.make_conv_right_pad(bad, "window_mean")
        self.assertEqual(e2b.make_conv_right_pad(self.u, "reflect_pad").tobytes(),
                         e2b.make_conv_right_pad(self.u.copy(), "reflect_pad").tobytes())

    def test_depthwise_mse_reflect_zero_error_and_zero_ratio(self):
        left = np.zeros((2, 4), dtype=np.float32)
        weight = np.ones((2, 1, 9), dtype=np.float32)
        # Build the non-truncated teacher tail using the exact reflected right pad.
        right = e2b.make_conv_right_pad(self.u, "reflect_pad")
        extended = np.concatenate([left, self.u, right], axis=1).astype(np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(extended, 9, axis=1)
        teacher = np.einsum("cek,ck->ce", windows, np.ones((2, 9), dtype=np.float64))[:, -4:]
        reflect = e2b.depthwise_tail_mse(self.u, left, weight, teacher, "reflect_pad")
        zero = e2b.depthwise_tail_mse(self.u, left, weight, teacher, "zero_pad")
        self.assertEqual(reflect["mse"], 0.0)
        self.assertGreater(zero["mse"], 0.0)
        self.assertEqual(e2b._ratio(reflect["sum_squared_error"], zero["sum_squared_error"]), 0.0)
        self.assertEqual(reflect["prediction_tail"].shape, (2, 4))

    def test_saved_activation_npz_screen_and_json(self):
        left = np.zeros((2, 4), dtype=np.float32)
        weight = np.ones((2, 9), dtype=np.float32)
        right = e2b.make_conv_right_pad(self.u, "reflect_pad")
        extended = np.concatenate([left, self.u, right], axis=1).astype(np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(extended, 9, axis=1)
        teacher = np.einsum("cek,ck->ce", windows, weight.astype(np.float64))[:, -4:].astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "where_out.npz"
            np.savez(path, where_out_0=self.u, conv_state_0=left,
                     depthwise_weight_0=weight, reference_tail_0=teacher)
            result = e2b.screen_activation_npz(path)
        self.assertEqual(result["layers"], [0])
        self.assertEqual(result["variants"]["reflect_pad"]["ratio_vs_zero"], 0.0)
        self.assertTrue(result["variants"]["reflect_pad"]["passes_0_72_gate"])
        self.assertEqual(result["variants"]["zero_pad"]["ratio_vs_zero"], 1.0)
        json.dumps(result, allow_nan=False)

    def test_capability_manifest_precise_runnable_and_blocked(self):
        manifest = {v["variant"]: v for v in e2b.variant_manifest()}
        self.assertEqual(set(manifest), set(e2b.ALL_VARIANTS))
        self.assertTrue(manifest["zero_pad"]["runnable"])
        self.assertTrue(manifest["window_mean"]["runnable"])
        for name in set(e2b.ALL_VARIANTS) - set(e2b.RUNNABLE):
            self.assertFalse(manifest[name]["runnable"])
            self.assertEqual(manifest[name]["status"], "BLOCKED")
            self.assertIn("transform", manifest[name]["blocked_reason"])
        self.assertIn("L18..23", manifest["halo_mask_tail4_l18_23"]["blocked_reason"])
        self.assertIn("nomask", manifest["halo_mask_tail4_l18_23"]["blocked_reason"])


class HarnessSchemaAndSelectionTests(unittest.TestCase):
    @staticmethod
    def _synthetic_run():
        tok = {"frame": 0, "horizon": 24, "token": 1, "piece": "▁x"}
        row = {"key": "synthetic", "ref": "x", "dur_s": 0.08, "T_expected": 1,
               "ticks": [], "chunks": [{"tokens": [tok]}], "committed_ids": [1],
               "committed_text": "x", "enc_s_total": 0.01, "enc_s_probe": 0.0,
               "dec_s_total": 0.001, "wall_s": 0.02, "chunk_ms_list": [1.0]}
        return e2a.finalize_run(row)

    def test_mandatory_schema_fields_present(self):
        result = mtkv.new_result_schema(experiment_id="test_exp2", track="A")
        for key in ("experiment_id", "track", "timestamp_iso", "git_sha", "git_dirty", "runtime",
                    "config", "dataset", "accuracy", "latency_s", "compute", "gate_verdict", "notes"):
            self.assertIn(key, result)
        for key in ("mutable_wer_by_h", "token_survival_by_h", "flicker_edits_per_100w",
                    "empty_count", "loop_4gram_count", "commit_exact_vs_u24"):
            self.assertIn(key, result["accuracy"])
        json.dumps(result, allow_nan=False)

    def test_exp2a_variant_selection_always_has_paired_control(self):
        selected = e2a._selected_variants("exp_fade_p8")
        self.assertEqual([v["variant"] for v in selected], ["unpadded_mean", "exp_fade_p8"])
        with self.assertRaises(ValueError):
            e2a._selected_variants("not_a_variant")

    def test_exp2b_selection_marks_requested_and_keeps_window_control(self):
        names, manifest = e2b._select("reflect_pad")
        self.assertEqual(names, ["window_mean"])
        requested = {v["variant"] for v in manifest if v["requested"]}
        self.assertEqual(requested, {"window_mean", "reflect_pad"})
        with self.assertRaises(ValueError):
            e2b._select("not_a_variant")

    def test_exp2a_synthetic_aggregate_has_kill_fields_and_real_compute_slots(self):
        run = self._synthetic_run()
        names = [v["variant"] for v in e2a.pad_grid()]
        rows = [{"key": "libri90:synthetic", "dur_s": 0.08,
                 "runs": {name: run for name in names}, "spine_ids_exact_vs_control": True}]
        args = e2a.parse_args([])
        result = e2a.aggregate_results(rows, args, {"threads": 2}, variants=names)
        self.assertEqual(result["accuracy"]["mutable_wer_by_h"]["6"], 0.0)
        self.assertIsNone(result["accuracy"]["token_survival_by_h"]["6"])  # no mutable probes in this fixture
        self.assertIsNone(result["accuracy"]["commit_exact_vs_u24"])
        self.assertTrue(result["diagnostics"]["commit_ids_exact_vs_unpadded_control"])
        self.assertEqual(result["latency_s"]["tick_s"], 0.32)
        self.assertEqual(result["compute"]["e2e_rtf"], 0.25)
        comparison = result["diagnostics"]["paired_comparisons"]["floor_const_p4"]
        self.assertIn("kill_criteria", comparison)
        self.assertTrue(comparison["kill_criteria"]["wer_h6_worse_or_within_plus_minus_0_2pp"])
        self.assertEqual(result["gate_verdict"], "FAIL")
        json.dumps(result, allow_nan=False)

    def test_exp2b_synthetic_aggregate_has_u24_parity_and_blocked_manifest(self):
        run = self._synthetic_run()
        names = ["zero_pad", "window_mean"]
        rows = [{"key": "libri90:synthetic", "dur_s": 0.08,
                 "runs": {name: run for name in names}, "u24_a24_control": run,
                 "parity_vs_u24": {name: {"exact": True, "maxabs_commit_frames": 0.0} for name in names}}]
        args = e2b.parse_args([])
        _selected_names, args._selected_manifest = e2b._select(args.variants)
        result = e2b.aggregate_results(rows, args, {"threads": 2}, names)
        self.assertTrue(result["accuracy"]["commit_exact_vs_u24"])
        self.assertEqual(result["diagnostics"]["u24_a24_control"]["A"], 24)
        self.assertEqual(result["diagnostics"]["u24_a24_control"]["spine_wer"], 0.0)
        self.assertIn("reflect_pad", result["diagnostics"]["blocked_reasons"])
        comparison = result["diagnostics"]["paired_comparisons_vs_window_mean"]["zero_pad"]
        self.assertIn("kill_criteria", comparison)
        self.assertIn("mse_ratio_above_0_72", comparison["kill_criteria"])
        self.assertEqual(result["gate_verdict"], "DIAGNOSTIC")
        json.dumps(result, allow_nan=False)

    def test_dry_run_flags_do_not_require_ort_arguments(self):
        a = e2a.parse_args(["--dry-run", "--datasets", "libri90,long27,canaries"])
        b = e2b.parse_args(["--dry-run", "--variants", "all"])
        self.assertTrue(a.dry_run)
        self.assertTrue(b.dry_run)
        self.assertEqual(a.a_min if hasattr(a, "a_min") else e2a.A_MIN, 6)
        self.assertIsNone(a.lock_max_wait)
        self.assertIsNone(b.lock_max_wait)

    def test_exp2a_dry_run_main_never_touches_heavy_lock_or_ort(self):
        raw = np.random.default_rng(9).normal(-8, 1, size=(128, 400)).astype(np.float32)
        item = {"key": "synthetic", "raw_mel": raw, "dur_s": 4.0, "ref": "x", "is_normalized": False}
        with mock.patch.object(e2a, "_load_work", return_value=[("libri90", item)]), \
                mock.patch.object(mtkv.HeavyLock, "__enter__", side_effect=AssertionError("lock touched")), \
                mock.patch.object(mtkv, "_ort_version", side_effect=AssertionError("ORT touched")), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = e2a.main(["--dry-run", "--variants", "floor_const_p4"])
        self.assertEqual(rc, 0)

    def test_exp2b_dry_run_main_never_touches_heavy_lock_or_ort(self):
        raw = np.random.default_rng(10).normal(-8, 1, size=(128, 400)).astype(np.float32)
        item = {"key": "synthetic", "raw_mel": raw, "dur_s": 4.0, "ref": "x", "is_normalized": False}
        with mock.patch.object(e2a, "_load_work", return_value=[("libri90", item)]), \
                mock.patch.object(mtkv.HeavyLock, "__enter__", side_effect=AssertionError("lock touched")), \
                mock.patch.object(mtkv, "_ort_version", side_effect=AssertionError("ORT touched")), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = e2b.main(["--dry-run", "--variants", "all"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
