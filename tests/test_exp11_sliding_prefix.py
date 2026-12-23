"""Pure tests for Exp 1.1 sliding-prefix scheduling, LA replay, aggregation, and gates.

No ONNX Runtime/model inference, datasets, heavy_eval.lock, network, or real sleeps.
"""
from __future__ import annotations

import json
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

from experiments import exp11_sliding_prefix_la as e11  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402


def raw(seconds: float = 3.0) -> np.ndarray:
    n = int(round(seconds * 100.0))
    return (np.arange(128 * n, dtype=np.float32).reshape(128, n) / 1000.0)


def trace(*tokens: tuple[int, int, str]) -> list[dict]:
    return [
        {"index": i, "frame": int(frame), "token": int(token), "piece": piece,
         "t_s": (int(frame) + 1) * e11.FRAME_S}
        for i, (frame, token, piece) in enumerate(tokens)
    ]


A = (1, 1, "▁a")
B = (5, 2, "▁b")
C = (9, 3, "▁c")
X = (5, 9, "▁x")


class ScriptRunner:
    """Cumulative-prefix fake; token content is independent of wall-clock pacing."""

    def __init__(self, by_end: dict[int, list[dict]], clock=None, pass_s: float = 0.1):
        self.by_end = dict(by_end)
        self.clock = clock
        self.pass_s = float(pass_s)
        self.calls: list[tuple[int, int]] = []
        self.pass_times: list[float] = []

    def __call__(self, _raw: np.ndarray, start: int, end: int) -> e11.PrefixDecode:
        self.calls.append((start, end))
        elapsed = self.pass_times.pop(0) if self.pass_times else self.pass_s
        if self.clock is not None:
            self.clock.advance(elapsed)
        toks = self.by_end.get(end)
        if toks is None:
            earlier = [k for k in self.by_end if k <= end]
            toks = self.by_end[max(earlier)] if earlier else []
        toks = [dict(t) for t in toks]
        return e11.PrefixDecode(
            text="".join(t["piece"] for t in toks).replace("▁", " ").strip(),
            trace=toks, enc_s=elapsed * 0.8, dec_s=elapsed * 0.2,
        )


def run_basic(*, config=None, clock=None, is_paced=True, by_end=None, ref="a b c",
              min_stable_ticks=2):
    config = config or e11.SweepConfig(100.0, 1.0, 0, 2, 0)
    clock = clock or paced.FakeClock(100.0)
    by_end = by_end or {100: trace(A), 200: trace(A, B), 300: trace(A, B, C)}
    runner = ScriptRunner(by_end, clock)
    item = {"key": "utt", "ref": ref, "dur_s": 3.0, "raw_mel": raw(), "is_normalized": False}
    with mock.patch.object(e11.mtkv, "_rss_mb", return_value=100.0), \
            mock.patch.object(e11.mtkv, "_peak_rss_mb", return_value=120.0):
        row = e11.run_utterance(
            config, item, runner, dataset="test", clock=clock, is_paced=is_paced,
            min_stable_ticks=min_stable_ticks,
        )
    return row, runner


class TestBufferAndSchedule(unittest.TestCase):
    def test_anchor_uses_committed_word_start_and_preserves_cap_and_left_context(self):
        words = [{"boundary_s": x} for x in (1.0, 3.5, 4.0, 5.4)]
        # Nominal cap edge=3.8; 4.0 is the first legal committed boundary.
        got = e11.choose_left_anchor(0.0, 7.0, words, 3.2)
        self.assertEqual(got, 4.0)
        self.assertLessEqual(7.0 - got, 3.2)
        self.assertGreaterEqual(7.0 - got, 1.6)
        # Anchors never move backward, even if an old word list is supplied again.
        self.assertEqual(e11.choose_left_anchor(got, 7.0, words, 3.2), got)

    def test_anchor_refuses_midword_cut_and_insufficient_left_context(self):
        self.assertEqual(e11.choose_left_anchor(0.0, 7.0, [{"boundary_s": 3.7}], 3.2), 0.0)
        # 6.0 would cap the buffer but leave only 1.0 s, below the mandatory 1.6 s.
        self.assertEqual(e11.choose_left_anchor(0.0, 7.0, [{"boundary_s": 6.0}], 3.2), 0.0)
        self.assertEqual(e11.choose_left_anchor(2.0, 7.0, [{"boundary_s": 3.5}], 3.2), 2.0)

    def test_anchor_validation(self):
        with self.assertRaises(ValueError):
            e11.choose_left_anchor(-0.1, 2.0, [], 3.2)
        with self.assertRaises(ValueError):
            e11.choose_left_anchor(0.0, 2.0, [], 1.6)
        with self.assertRaises(ValueError):
            e11.choose_left_anchor(3.0, 2.0, [], 3.2)

    def test_prefix_horizon_is_real_audio_and_never_right_padded(self):
        self.assertEqual(e11.prefix_slice_bounds(4.0, 4, 500, 0.8), (80, 368))
        self.assertEqual(e11.prefix_slice_bounds(0.24, 12, 500), (0, 0))
        # Beyond EOS the horizon-adjusted final tick clamps to exactly the real utterance end.
        self.assertEqual(e11.prefix_slice_bounds(3.96, 12, 300), (0, 300))
        with self.assertRaises(ValueError):
            e11.prefix_slice_bounds(-0.1, 0, 300)

    def test_nominal_schedule_has_exact_horizon_adjusted_eos(self):
        self.assertEqual(e11.nominal_tick_times(1.0, 0.32, 4),
                         [0.32, 0.64, 0.96, 1.28, 1.32])
        self.assertEqual(e11.nominal_tick_times(0.1, 0.32, 0), [0.1])

    def test_adaptive_overload_guard_formula_and_validation(self):
        self.assertEqual(e11.adaptive_hop_s(0.32, 0.1), 0.32)
        self.assertAlmostEqual(e11.adaptive_hop_s(0.32, 0.5), 0.575)
        self.assertEqual(e11.adaptive_hop_s(0.24, 3.0), 2.0)
        for bad in (-0.1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                e11.adaptive_hop_s(0.32, bad)

    def test_adaptive_guard_changes_actual_tick_schedule(self):
        clock = paced.FakeClock()
        row, _ = run_basic(clock=clock)
        # Replace with explicit script so the first 0.5 s pass triggers 0.575 s next hop.
        config = e11.SweepConfig(100.0, 0.32, 0, 2, 0)
        clock = paced.FakeClock()
        runner = ScriptRunner({100: trace(A), 200: trace(A, B), 300: trace(A, B, C)}, clock)
        runner.pass_times = [0.5, 0.1]
        with mock.patch.object(e11.mtkv, "_rss_mb", return_value=1.0), \
                mock.patch.object(e11.mtkv, "_peak_rss_mb", return_value=1.0):
            row = e11.run_utterance(config, {"key": "u", "ref": "", "raw_mel": raw()}, runner,
                                    dataset="test", clock=clock)
        self.assertAlmostEqual(row["ticks"][0]["now_s"], 0.32)
        self.assertAlmostEqual(row["ticks"][1]["now_s"], 0.895)
        self.assertAlmostEqual(row["ticks"][2]["now_s"], 1.215)


class GrowingWordsRunner:
    """Fake active-window decoder returning batch-local frames for absolute word positions."""

    def __init__(self, clock):
        self.clock = clock
        self.calls = []

    def __call__(self, _raw, start, end):
        self.calls.append((start, end))
        self.clock.advance(0.01)
        toks = []
        anchor_frame = start // 8
        for global_frame in range(1, 60, 10):
            if anchor_frame <= global_frame < end // 8:
                toks.extend(trace((global_frame - anchor_frame, global_frame, f"▁w{global_frame}")))
        return e11.PrefixDecode(
            text="".join(t["piece"] for t in toks).replace("▁", " ").strip(),
            trace=toks, enc_s=0.008, dec_s=0.002,
        )


class TestLocalAgreementIntegration(unittest.TestCase):
    def test_la2_progressive_commit_and_eos_holdback_flush(self):
        row, runner = run_basic()
        self.assertEqual([c[1] for c in runner.calls], [100, 200, 300])
        self.assertEqual(row["final_text"], "a b c")
        self.assertEqual(row["commit_text"], "a b c")
        self.assertEqual(row["final_wer"]["wer"], 0.0)
        self.assertEqual(row["commit_wer"]["wer"], 0.0)
        self.assertEqual(row["ticks"][0]["new_committed"], 0)
        self.assertEqual(row["ticks"][1]["new_committed"], 1)
        self.assertEqual(row["ticks"][2]["new_committed"], 1)
        self.assertFalse(row["eos_conflict"])
        self.assertEqual(row["la_counters"]["spine_commits"], 1)
        self.assertEqual(row["retraction_words"], 0)
        self.assertEqual(row["retraction_per_1000"], 0.0)

    def test_holdback_one_flushes_only_at_eos(self):
        row, _ = run_basic(config=e11.SweepConfig(100.0, 1.0, 0, 2, 1))
        # Stable prefixes commit through B before EOS; C is the trailing held-back token.
        self.assertEqual(row["ticks"][-1]["new_committed"], 1)
        self.assertEqual(row["commit_text"], "a b c")
        self.assertEqual(row["commit_events"][-1]["word"], "c")

    def test_visible_retraction_is_counted_per_1000_reference_words(self):
        by_end = {100: trace(A, B), 200: trace(A, X), 300: trace(A, X)}
        row, _ = run_basic(config=e11.SweepConfig(100.0, 1.0, 0, 1, 99),
                           by_end=by_end, ref="a x", min_stable_ticks=2)
        self.assertFalse(row["ticks"][1]["rewritten"])
        self.assertTrue(row["ticks"][2]["rewritten"])
        self.assertEqual(row["retraction_words"], 1)
        self.assertEqual(row["retraction_per_1000"], 500.0)
        self.assertEqual(row["final_text"], "a x")

    def test_strict_policy_never_uncommits_on_late_conflict(self):
        by_end = {100: trace(A, B), 200: trace(A, X), 300: trace(A, X)}
        row, _ = run_basic(config=e11.SweepConfig(100.0, 1.0, 0, 1, 0),
                           by_end=by_end, ref="a x", min_stable_ticks=1)
        self.assertTrue(row["ticks"][1]["agreement_failure"])
        self.assertTrue(row["eos_conflict"])
        self.assertEqual(row["commit_text"], "a b")
        self.assertEqual(row["final_text"], "a x")

    def test_early_empty_horizon_ticks_do_not_call_model(self):
        config = e11.SweepConfig(100.0, 0.24, 12, 2, 0)
        clock = paced.FakeClock()
        runner = ScriptRunner({300: trace(A, B, C)}, clock)
        with mock.patch.object(e11.mtkv, "_rss_mb", return_value=1.0), \
                mock.patch.object(e11.mtkv, "_peak_rss_mb", return_value=1.0):
            row = e11.run_utterance(config, {"key": "u", "ref": "a b c", "raw_mel": raw()}, runner,
                                    dataset="test", clock=clock)
        self.assertEqual(row["ticks"][0]["raw_end"], 0)
        self.assertNotIn((0, 0), runner.calls)
        self.assertEqual(row["final_prefix_bounds"], [0, 300])
        self.assertEqual(row["final_text"], "a b c")

    def test_sliding_cap_preserves_carry_without_duplicate_words(self):
        config = e11.SweepConfig(3.2, 1.0, 0, 1, 0)
        clock = paced.FakeClock()
        runner = GrowingWordsRunner(clock)
        words = " ".join(f"w{frame}" for frame in range(1, 60, 10))
        item = {"key": "long", "ref": words, "raw_mel": raw(6.0), "is_normalized": False}
        with mock.patch.object(e11.mtkv, "_rss_mb", return_value=1.0), \
                mock.patch.object(e11.mtkv, "_peak_rss_mb", return_value=1.0):
            row = e11.run_utterance(config, item, runner, dataset="test", clock=clock,
                                    min_stable_ticks=1)
        self.assertGreaterEqual(row["anchor_shift_count"], 3)
        self.assertEqual(row["cap_blocked_count"], 0)
        self.assertTrue(all(t["active_width_s"] <= 3.2 + 1e-9 for t in row["ticks"]))
        self.assertEqual(row["final_text"], words)
        self.assertEqual(row["commit_text"], words)
        self.assertEqual(row["final_wer"]["wer"], 0.0)
        # The first carried word occurs exactly once even after several anchor shifts.
        self.assertEqual(row["final_text"].split().count("w1"), 1)


class TestPacedMetrics(unittest.TestCase):
    def test_absolute_deadlines_ttft_lag_and_compute_rtf(self):
        clock = paced.FakeClock(100.0)
        row, _ = run_basic(clock=clock)
        self.assertEqual(row["start_monotonic_s"], 100.0)
        self.assertAlmostEqual(row["ttft_s"], 1.1)
        self.assertAlmostEqual(row["interim_events"][0]["lag_s"], 1.1 - 0.16)
        self.assertAlmostEqual(row["compute_s"], 0.3)
        self.assertAlmostEqual(row["rtf"], 0.1)
        self.assertAlmostEqual(row["wall_s"], 3.1)
        self.assertEqual(row["n_ticks"], 3)
        self.assertTrue(all(t["lateness_s"] == 0.0 for t in row["ticks"]))

    def test_unpaced_mode_has_wer_and_compute_but_null_gate_lag(self):
        row, _ = run_basic(is_paced=False)
        self.assertEqual(row["final_wer"]["wer"], 0.0)
        self.assertIsNotNone(row["rtf"])
        self.assertIsNone(row["ttft_s"])
        self.assertIsNone(row["commit_ttft_s"])
        self.assertTrue(all(e["lag_s"] is None for e in row["interim_events"]))


class TestAggregationAndGates(unittest.TestCase):
    def summary(self, **updates):
        base = {
            "h_right": 4, "paced": True, "wer_percent": 7.5,
            "interim_lag_p50_s": 0.65, "rtf": 0.55, "commit_wer_percent": 2.65,
        }
        base.update(updates)
        return base

    def test_pass_boundaries_and_non_h4_diagnostic(self):
        got = e11.evaluate_gate(self.summary())
        self.assertEqual(got["gate_verdict"], "PASS")
        self.assertTrue(all(got["pass_criteria"].values()))
        self.assertEqual(e11.evaluate_gate(self.summary(h_right=6))["gate_verdict"], "DIAGNOSTIC")

    def test_hard_kills_take_precedence(self):
        got = e11.evaluate_gate(self.summary(wer_percent=10.01, rtf=0.76))
        self.assertEqual(got["gate_verdict"], "KILL")
        self.assertTrue(all(got["kill_criteria"].values()))
        self.assertEqual(e11.evaluate_gate(self.summary(wer_percent=10.0))["gate_verdict"], "FAIL")
        at_rtf_kill_boundary = e11.evaluate_gate(self.summary(rtf=0.75))
        self.assertEqual(at_rtf_kill_boundary["gate_verdict"], "FAIL")
        self.assertFalse(at_rtf_kill_boundary["kill_criteria"]["rtf_gt_0_75"])

    def test_measured_miss_is_fail_and_missing_paced_lag_is_diagnostic(self):
        self.assertEqual(e11.evaluate_gate(self.summary(wer_percent=8.0))["gate_verdict"], "FAIL")
        got = e11.evaluate_gate(self.summary(interim_lag_p50_s=None, paced=False))
        self.assertEqual(got["gate_verdict"], "DIAGNOSTIC")
        # A measured hard KILL does not get hidden by absent latency.
        self.assertEqual(e11.evaluate_gate(self.summary(wer_percent=11.0, paced=False,
                                                         interim_lag_p50_s=None))["gate_verdict"], "KILL")

    def test_wer_h_aggregation_is_corpus_pooled_not_macro_average(self):
        config = e11.SweepConfig(4.8, 0.32, 4, 2, 0)

        def row(edits, words):
            return {
                "dur_s": 10.0, "compute_s": 1.0, "wall_s": 10.0, "paced": True,
                "final_wer": {"edits": edits, "penalty": 0, "words": words},
                "commit_wer": {"edits": edits, "penalty": 0, "words": words},
                "interim_events": [{"lag_s": 0.5}], "commit_events": [{"lag_s": 0.7}],
            }

        got = e11.summarize_config(config, [row(1, 10), row(1, 100)])
        self.assertEqual(got["wer_percent"], round(100.0 * 2.0 / 110.0, 6))
        self.assertNotAlmostEqual(got["wer_percent"], 5.5)
        self.assertEqual(got["interim_lag_p50_s"], 0.5)
        self.assertEqual(got["commit_lag_p50_s"], 0.7)

    def test_result_schema_has_mandatory_plan_fields_and_is_json_safe(self):
        row, _ = run_basic(config=e11.PRIMARY_CONFIG)
        # The fake run uses hop=PRIMARY.hop but only three seconds of audio; it is still real row data.
        args = e11.parse_args(["--datasets", "test", "--w-caps", "4.8", "--hops", "0.32",
                               "--h-rights", "4", "--la-k", "2", "--holdbacks", "0"])
        # Re-label the synthetic h0 row as h4 only to exercise schema plumbing, not gate evidence.
        row["config_id"] = e11.PRIMARY_CONFIG.config_id
        row["config"] = e11.PRIMARY_CONFIG.as_dict()
        result = e11.result_schema([row], [e11.PRIMARY_CONFIG], args, {"ep": "SIMULATED_NO_ORT"},
                                   measurement_label="SIMULATED", planned_rows=1,
                                   preflight=[{"ok": True}])
        for key in ("experiment_id", "runtime", "config", "dataset", "accuracy", "latency_s",
                    "compute", "gate_verdict", "pass_criteria", "kill_criteria", "configurations"):
            self.assertIn(key, result)
        self.assertEqual(result["config"]["zero_padded_attention_keys"], 0)
        self.assertEqual(result["config"]["zero_padded_audio_frames"], 0)
        self.assertIn("h4_wer", result["accuracy"])
        self.assertIn("commit_WER", result["accuracy"])
        self.assertIn("interim_lag_p50", result["latency_s"])
        self.assertIn("rtf", result["compute"])
        json.dumps(result, allow_nan=False)


class TestDryRunGuard(unittest.TestCase):
    def test_dry_run_writes_schema_without_ort_or_heavy_lock(self):
        work = [("libri90", {"key": "u", "ref": "a", "dur_s": 1.0,
                             "raw_mel": raw(1.0), "is_normalized": False})]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "exp11.json"
            argv = ["--datasets", "libri90", "--w-caps", "4.8", "--hops", "0.32",
                    "--h-rights", "4", "--la-k", "2", "--holdbacks", "0",
                    "--out-json", str(out), "--ckpt-dir", "", "--dry-run"]
            with mock.patch.object(e11, "load_work_items", return_value=work), \
                    mock.patch.object(e11.paced, "disk_space_preflight", return_value={"ok": True}) as preflight, \
                    mock.patch.object(e11, "build_real_runner", side_effect=AssertionError("ORT touched")), \
                    mock.patch.object(e11.paced, "HeavyLock", side_effect=AssertionError("lock touched")):
                self.assertEqual(e11.main(argv), 0)
            self.assertTrue(all(call.kwargs["min_free_bytes"] == 1024**3
                                for call in preflight.call_args_list))
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["measurement_label"], "NOT_MEASURED")
            self.assertEqual(result["gate_verdict"], "DIAGNOSTIC")
            self.assertIsNone(result["accuracy"]["h4_wer"])
            self.assertIsNone(result["latency_s"]["interim_lag_p50"])
            self.assertEqual(result["diagnostics"]["planned_config_rows"], 1)


if __name__ == "__main__":
    unittest.main()
