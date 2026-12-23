"""Pure tests for Exp 1.3 MT-KV optimization and PC-Softmax hooks.

No ONNX Runtime/model inference, heavy_eval.lock, network, datasets, or sleeps.
"""
from __future__ import annotations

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

from experiments import exp13_mtkv_opt as opt  # noqa: E402
from experiments import exp13_pc_softmax_probe as pc  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402


def _piece(frame: int, token: int, text: str, horizon: int = 8) -> dict:
    return {"frame": int(frame), "token": int(token), "piece": text,
            "t_s": (frame + 1) * 0.08, "horizon": int(horizon)}


def _synthetic_trace() -> dict:
    ticks = [
        {"kind": "warmup_probe", "spine_s": 0, "tick_E": 10,
         "tokens": [_piece(1, 1, "▁a"), _piece(2, 2, "▁b")]},
        {"kind": "warmup_probe", "spine_s": 0, "tick_E": 14,
         "tokens": [_piece(1, 1, "▁a"), _piece(2, 9, "▁x")]},
    ]
    chunks = [{
        "kind": "commit", "spine_s_before": 0, "spine_s_after": 16,
        "emitted_before": 0, "emitted_after": 16,
        "tokens": [_piece(1, 1, "▁a"), _piece(2, 9, "▁x")],
    }]
    return {"key": "synthetic", "ref": "a x", "committed_text": "a x",
            "ticks": ticks, "chunks": chunks}


class TestEnergyGate(unittest.TestCase):
    def test_strict_low_duration_and_speech_reset(self):
        gate = opt.EnergyProbeGate()
        silence = np.full((128, 32), math.log(0.1), dtype=np.float32)
        first = gate.update(silence)
        self.assertTrue(first["skip"] is False)
        self.assertTrue(gate.calibrated)
        self.assertAlmostEqual(gate.noise_floor_db, -10.0, delta=1e-5)
        self.assertFalse(gate.update(silence)["skip"])  # exactly 0.32 s is not enough
        self.assertAlmostEqual(gate.low_s, 0.32)
        self.assertTrue(gate.update(silence[:, :1])["skip"])
        self.assertGreater(gate.low_s, 0.32)
        speech = np.full((128, 1), math.log(100.0), dtype=np.float32)
        self.assertFalse(gate.update(speech)["skip"])
        self.assertEqual(gate.low_s, 0.0)

    def test_gate_is_explicit_energy_backend_and_validates_shape(self):
        gate = opt.EnergyProbeGate()
        self.assertIn("energy_logmel", gate.label)
        self.assertIn("0.32s", gate.label)
        with self.assertRaises(ValueError):
            gate.update(np.zeros((127, 4), dtype=np.float32))


class TestIncrementalGeometryAndState(unittest.TestCase):
    def test_q8_schedule_and_warmup_only_reuse(self):
        schedule = mtkv.cycle_schedule(8, 16, 24, 6)
        self.assertEqual(schedule["warmup_probes"], [14, 22, 30, 38])
        self.assertEqual(schedule["steady_probes"], [32])
        previous_s = previous_e = None
        geometries = []
        for e in schedule["warmup_probes"]:
            geometry = opt.probe_call_geometry(0, e, previous_s, previous_e)
            geometries.append(geometry)
            previous_s, previous_e = 0, e
        self.assertEqual([g.encoded_rows for g in geometries], [14, 8, 8, 8])
        self.assertEqual([g.reused_rows for g in geometries], [0, 14, 22, 30])
        steady = opt.probe_call_geometry(16, 32, 0, 38)
        self.assertEqual(steady.encoded_rows, 32)  # new spine: no cross-commit reuse
        self.assertEqual(steady.reused_rows, 0)

    def test_noncontiguous_extension_fails_back_to_full_probe(self):
        geometry = opt.probe_call_geometry(0, 30, 0, 14)
        self.assertFalse(geometry.incremental)
        self.assertEqual(geometry.encoded_rows, 30)
        with self.assertRaises(ValueError):
            opt.probe_call_geometry(0, 0, None, None)

    def test_bounded_prefix_retention(self):
        self.assertEqual(opt.retained_prefix_bounds(120, 16, 128), (8, 136, 128))
        self.assertEqual(opt.retained_prefix_bounds(0, 8, 128), (0, 8, 8))
        self.assertEqual(opt.retained_prefix_bounds(4, 8, None), (0, 12, 12))
        feeds = opt.state_slice_feeds(8)
        np.testing.assert_array_equal(feeds[opt.FLEX_STATE_START], [8])
        np.testing.assert_array_equal(feeds[opt.FLEX_STATE_END], [12])

    def test_full_probe_prefix_state_retains_all_rows_and_mel_left_cache(self):
        encoder = object.__new__(opt.FlexibleStateMTKVEncoder)
        encoder.cache_window = 128
        encoder._past_key = {f"past_key_{k}": None for k in range(24)}
        encoder._past_value = {f"past_value_{k}": None for k in range(24)}
        encoder._conv_state = {
            f"conv_state_{k}": np.zeros((1, 1024, 4), dtype=np.float32) for k in range(24)}
        encoder._mel = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
        encoder._mel_start = 0
        encoder.cache_len = 8  # base core-only cursor; full-prefix helper advances it to E=8
        chunk = SimpleNamespace(cache_len_before=0, T_new=8, T_total=8,
                                emitted_before=0, cache_len_after=8)
        outputs = {}
        for k in range(24):
            pk = np.full((1, 8, 128, 8), k + 1, dtype=np.float32)
            pv = np.full((1, 8, 8, 128), k + 2, dtype=np.float32)
            outputs[f"present_key_{k}"] = pk
            outputs[f"present_value_{k}"] = pv
        encoder._retain_full_probe_prefix(chunk, outputs)
        self.assertEqual(encoder.cache_len, 8)
        self.assertEqual(encoder.past_len, 8)
        self.assertEqual(encoder._mel_start, 56)
        self.assertEqual(encoder._mel.shape, (128, 8))
        np.testing.assert_array_equal(encoder._cache8, encoder._mel)
        self.assertEqual(encoder._past_key["past_key_0"].shape, (1, 8, 128, 8))
        self.assertEqual(encoder._past_value["past_value_23"].shape, (1, 8, 8, 128))


class TestPCSoftmaxMath(unittest.TestCase):
    def test_background_trim_sigma_and_exact_b_pc(self):
        logits = np.arange(10, dtype=np.float64)
        stats = pc.background_stats(logits, T_ref=28)
        self.assertEqual(stats["m"], 18)
        self.assertEqual(stats["n_trimmed_top"], 1)
        np.testing.assert_array_equal(stats["trimmed_logits"], np.arange(9))
        self.assertEqual(stats["mu_bg"], 4.0)
        expected_sigma = min(3.0, 1.25 * np.std(np.arange(9)))
        self.assertAlmostEqual(stats["sigma_bg"], expected_sigma)
        expected_b = math.log(18) + 4.0 + 0.5 * expected_sigma**2
        self.assertAlmostEqual(stats["b_pc"], expected_b)
        self.assertAlmostEqual(stats["weight"], math.exp(expected_b - 9.0))

    def test_denominator_adds_exact_weight_and_argmax_is_preserved(self):
        logits = np.asarray([1.0, 2.0, 3.0])
        values = np.eye(3)
        result = pc.pc_attention(logits, values, T_ref=4)
        expected_exp = np.exp(logits - 3.0)
        trimmed = np.asarray([1.0, 2.0, 3.0])  # floor(0.15 * 3) = 0 trimmed
        mu = float(trimmed.mean())
        sigma = min(3.0, 1.25 * float(trimmed.std(ddof=0)))
        expected_weight = math.exp(math.log(1) + mu + 0.5 * sigma**2 - 3.0)
        self.assertAlmostEqual(result["weight"], expected_weight, places=15)
        self.assertEqual(result["active_exp_sum"], float(expected_exp.sum()))
        self.assertEqual(result["denominator"], float(expected_exp.sum()) + expected_weight)
        self.assertAlmostEqual(result["background_probability"],
                               result["weight"] / result["denominator"])
        self.assertEqual(int(np.argmax(result["probabilities"])), 2)
        self.assertEqual(int(np.argmax(result["plain_probabilities"])), 2)
        self.assertAlmostEqual(float(result["probabilities"].sum() + result["background_probability"]), 1.0)

    def test_m_zero_is_exact_noop(self):
        logits = np.asarray([-2.0, 0.5, 0.25, 3.0])
        values = np.arange(8, dtype=np.float64).reshape(4, 2)
        result = pc.pc_attention(logits, values, T_ref=4, mean_field=True)
        self.assertEqual(result["m"], 0)
        self.assertEqual(result["weight"], 0.0)
        self.assertIsNone(result["b_pc"])
        np.testing.assert_array_equal(result["probabilities"], result["plain_probabilities"])
        plain_context = np.tensordot(result["plain_probabilities"], values, axes=(0, 0))
        np.testing.assert_allclose(result["context"], plain_context, rtol=0, atol=1e-15)
        self.assertEqual(result["background_probability"], 0.0)

    def test_mean_field_numerator_and_custom_background_value(self):
        logits = np.asarray([0.0, 1.0, 2.0])
        values = np.asarray([[0.0], [2.0], [4.0]])
        zero = pc.pc_attention(logits, values, T_ref=4, mean_field=False)
        mean = pc.pc_attention(logits, values, T_ref=4, mean_field=True)
        np.testing.assert_allclose(mean["v_bg_mean"], [2.0])
        np.testing.assert_allclose(mean["context"], zero["context"] + mean["background_probability"] * 2.0)
        custom = pc.pc_attention(logits, values, T_ref=4, mean_field=True, v_bg_mean=[10.0])
        np.testing.assert_allclose(custom["context"], zero["context"] + custom["background_probability"] * 10.0)
        np.testing.assert_allclose(zero["context"], mean["context"] - mean["background_probability"] * 2.0)

    def test_future_scope_q8a6_and_mtkv_h6_use_18_missing_keys(self):
        hook = pc.PCSoftmaxHook("mean_field")
        for _target in pc.TARGETS:
            result = hook([0.0, 1.0], [[1.0], [3.0]])
            self.assertEqual(result["m"], 18)
            self.assertEqual(result["missing_future"], 18)
            self.assertEqual(result["active_future"], 6)
            self.assertEqual(result["reference_future"], 24)
            self.assertEqual(result["scope"], "missing_future_keys_only")

    def test_invalid_active_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            pc.background_stats([0.0, np.nan], 2)
        with self.assertRaises(ValueError):
            pc.pc_attention([0.0, -np.inf], [[1.0], [2.0]], 2)
        with self.assertRaises(ValueError):
            pc.pc_attention([0.0, 1.0], [[1.0]], 2)
        with self.assertRaises(ValueError):
            pc.PCSoftmaxHook("not_a_variant")


class TestPCGatesAndDriver(unittest.TestCase):
    def test_h6_pass_boundary_and_intermediate_fail(self):
        base = {"h6_baseline_wer": 16.73, "u24_regressions": 0,
                "q8a6_baseline_collapses": None, "q8a6_rescued": None}
        passed = pc.evaluate_pc_gate({**base, "h6_variant_wer": 14.73})
        self.assertEqual(passed["gate_verdict"], "PASS")
        self.assertAlmostEqual(passed["h6_wer_cut_pp"], 2.0)
        self.assertEqual(pc.evaluate_pc_gate({**base, "h6_variant_wer": 14.74})["gate_verdict"], "FAIL")

    def test_kill_boundary_and_missing_evidence(self):
        base = {"h6_baseline_wer": 16.73, "u24_regressions": 0}
        self.assertEqual(pc.evaluate_pc_gate({**base, "h6_variant_wer": 15.24})["gate_verdict"], "KILL")
        self.assertEqual(pc.evaluate_pc_gate({**base, "h6_variant_wer": 15.23})["gate_verdict"], "FAIL")
        self.assertEqual(pc.evaluate_pc_gate({"u24_regressions": 0})["gate_verdict"], "DIAGNOSTIC")

    def test_half_collapse_rescue_pass_requires_zero_u24_regressions(self):
        summary = {"h6_baseline_wer": 16.73, "h6_variant_wer": 16.0,
                   "q8a6_baseline_collapses": 12, "q8a6_rescued": 6, "u24_regressions": 0}
        self.assertEqual(pc.evaluate_pc_gate(summary)["gate_verdict"], "PASS")
        self.assertEqual(pc.evaluate_pc_gate({**summary, "u24_regressions": 1})["gate_verdict"], "FAIL")
        self.assertEqual(pc.evaluate_pc_gate({**summary, "q8a6_rescued": 5})["gate_verdict"], "KILL")

    def test_mock_ort_adapter_runs_inside_lock_and_pools_wer(self):
        events = []

        class DummyLock:
            def __init__(self, *args, **kwargs):
                self.wait_s = 0.0

            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, *args):
                events.append("exit")
                return False

        def executor(*, target, variant, hook):
            events.append((target, variant))
            self.assertEqual(variant, "v0")
            self.assertIsInstance(hook, pc.PCSoftmaxHook)
            if target == "mtkv_h6":
                return {"h6_baseline_edits": 20, "h6_baseline_words": 100,
                        "h6_variant_edits": 18, "h6_variant_words": 100}
            return {"q8a6_rows": 12, "q8a6_baseline_collapses": 12,
                    "q8a6_rescued": 6, "u24_regressions": 0}

        result = pc.run_ort_driver(executor, variants=("v0",), lock_factory=DummyLock)
        self.assertEqual(events[0], "enter")
        self.assertEqual(events[-1], "exit")
        self.assertEqual(result["variants"]["v0"]["gate_verdict"], "PASS")
        self.assertAlmostEqual(result["variants"]["v0"]["h6_wer_cut_pp"], 2.0)
        self.assertEqual(result["variants"]["v0"]["q8a6_rescue_fraction"], 0.5)
        self.assertFalse(result["production_onnx_modified"])


class TestLocalAgreementReplay(unittest.TestCase):
    def test_chronological_merge_and_retraction_metrics(self):
        row = _synthetic_trace()
        events = opt.ordered_trace_events(row)
        self.assertEqual([event["kind"] for event in events],
                         ["warmup_probe", "warmup_probe", "commit"])
        replay = opt.replay_la_row(row, k=2, holdback=0, max_rewrites=1)
        self.assertTrue(replay["completed"])
        self.assertEqual(replay["events_processed"], 3)
        self.assertEqual(replay["retraction_words"], 1)
        self.assertEqual(replay["flicker_edits"], 3)  # ""->"a b" (2) + "a b"->"a x" (1)
        self.assertEqual(replay["final_committed_text"], "a x")
        self.assertTrue(replay["final_commit_matches_spine"])

    def test_grid_has_27_unique_configs_and_summary_pooling(self):
        grid = opt.la_grid()
        self.assertEqual(len(grid), 27)
        self.assertEqual(len({config["config_id"] for config in grid}), 27)
        replay = opt.replay_la_row(_synthetic_trace(), k=2, holdback=0, max_rewrites=1)
        summary = opt._summarize_la_rows(grid[0], [replay, replay])
        self.assertEqual(summary["retraction_per_1000_ref_words"], 500.0)
        self.assertEqual(summary["flicker_edits_per_100_spine_words"], 150.0)
        self.assertEqual(summary["spine_conflict_rows"], 0)

    def test_saved_trace_loader_and_sweep_are_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            signature = {"experiment_id": "synthetic", "q_tick": 4}
            (root / "run_signature.json").write_text(json.dumps(signature), encoding="utf-8")
            source = json.dumps(_synthetic_trace()) + "\n"
            rows_path = root / "rows.jsonl"
            rows_path.write_text(source, encoding="utf-8")
            result = opt.sweep_saved_traces(root)
            self.assertEqual(rows_path.read_text(encoding="utf-8"), source)
            self.assertEqual(len(result["configurations"]), 27)
            self.assertEqual(result["source"]["n_rows"], 1)
            self.assertEqual(result["source"]["n_probe_ticks"], 2)
            self.assertTrue(result["source"]["read_only"])
            self.assertEqual(result["measurement_label"], "REPLAY_SAVED_TRACES_NO_ORT")
            self.assertIsNotNone(result["best_zero_conflict_by_flicker"])
            json.dumps(result, allow_nan=False)


class TestDriverDryRun(unittest.TestCase):
    def test_dry_run_has_five_clock_schema_and_never_touches_lock(self):
        raw = np.zeros((128, 100), dtype=np.float32)
        work = [("simulated", {"key": "x", "raw_mel": raw, "dur_s": 1.0, "is_normalized": False})]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "dry.json"
            with mock.patch.object(opt.paced, "load_work_items", return_value=work), \
                    mock.patch.object(opt.paced, "disk_space_preflight", return_value={"ok": True}), \
                    mock.patch.object(opt.mtkv, "HeavyLock", side_effect=AssertionError("heavy lock touched")):
                code = opt.main(["--dry-run", "--arms", "vad,q8_reuse", "--out-json", str(output)])
            self.assertEqual(code, 0)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["measurement_label"], "NOT_MEASURED")
            for arm in ("vad", "q8_reuse"):
                latency = result["arms"][arm]["latency_s"]
                for key in ("ttft_p50", "mutable_lag_p50", "mutable_lag_p95", "spine_lag_p50"):
                    self.assertIn(key, latency)
                    self.assertIsNone(latency[key])
            self.assertEqual(result["single_max_baseline_rtf"], 0.45436)


if __name__ == "__main__":
    unittest.main()
