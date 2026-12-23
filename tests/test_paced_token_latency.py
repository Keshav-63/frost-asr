"""Pure clock/timeline tests for experiments/paced_token_latency.py.

No ONNX Runtime/model inference, datasets, heavy_eval.lock, network, or wall-time sleeps.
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

from experiments import paced_token_latency as paced  # noqa: E402


def _raw(n=500):
    # Nonconstant values catch accidental all-ahead normalization in future changes.
    return np.arange(128 * n, dtype=np.float32).reshape(128, n) / 1000.0


def _script_two_chunks():
    return [
        paced.SimChunkSpec(200, ((2, 11, "▁first"), (5, 12, "▁second")), enc_s=0.20, dec_s=0.02),
        paced.SimChunkSpec(300, ((18, 13, "▁third"),), enc_s=0.10, dec_s=0.01),
    ]


def _run(script=None, *, raw=None, rate=1.0, config="u24", label="SIMULATED"):
    raw = _raw() if raw is None else raw
    script = _script_two_chunks() if script is None else script
    clock = paced.FakeClock(100.0)
    adapter = paced.SimulatedRawMelAdapter(script, clock)
    row = paced.run_paced_utterance(
        adapter, raw, key="utt", dataset="test", config=config, rate=rate,
        clock=clock, measurement_label=label)
    return row, clock


class TestPureStatsAndValidation(unittest.TestCase):
    def test_linear_percentiles_and_empty_stats(self):
        xs = [0.0, 1.0, 2.0, 3.0]
        self.assertEqual(paced.percentile(xs, 0.0), 0.0)
        self.assertEqual(paced.percentile(xs, 0.5), 1.5)
        self.assertAlmostEqual(paced.percentile(xs, 0.95), 2.85)
        self.assertEqual(paced.percentile([2.0], 0.95), 2.0)
        self.assertIsNone(paced.percentile([], 0.5))
        self.assertEqual(paced.time_stats([]), {"n": 0, "mean": None, "p50": None, "p95": None, "max": None})
        with self.assertRaises(ValueError):
            paced.percentile(xs, 1.01)

    def test_bad_rate_feed_and_mel_are_rejected(self):
        for rate in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                _run(rate=rate)
        with self.assertRaises(ValueError):
            paced.run_paced_utterance(
                paced.SimulatedRawMelAdapter([]), _raw(10), feed_ms=0.0, clock=paced.FakeClock())
        with self.assertRaises(ValueError):
            paced.run_paced_utterance(
                paced.SimulatedRawMelAdapter([]), np.zeros((127, 10), np.float32), clock=paced.FakeClock())


class TestPacedTimelineMath(unittest.TestCase):
    def test_ttft_lag_gaps_encoder_and_deadlines(self):
        row, clock = _run()
        self.assertEqual(clock.label, "FakeClock")
        self.assertEqual(row["start_monotonic_s"], 100.0)
        self.assertAlmostEqual(row["TTFT_wall_s"], 2.22)
        self.assertAlmostEqual(row["first_token_audio_t_s"], 0.24)
        self.assertAlmostEqual(row["first_committed_lag_s"], 2.22 - 0.24)
        self.assertEqual([round(t["lag_s"], 9) for t in row["committed_tokens"]], [1.98, 1.74, 1.59])
        self.assertEqual(row["committed_token_lag_s_stats"]["p50"], 1.74)
        self.assertIsNone(row["committed_tokens"][0]["inter_token_gap_s"])
        self.assertAlmostEqual(row["committed_tokens"][1]["inter_token_gap_s"], 0.0)
        self.assertAlmostEqual(row["committed_tokens"][2]["inter_token_gap_s"], 0.89)
        self.assertAlmostEqual(row["inter_token_gap_s_stats"]["p50"], 0.445)
        self.assertAlmostEqual(row["chunks"][0]["enc_done_wall_s"], 2.20)
        self.assertAlmostEqual(row["chunks"][0]["visible_wall_s"], 2.22)
        self.assertAlmostEqual(row["chunks"][1]["inter_chunk_gap_s"], 0.89)
        self.assertEqual(len(row["encoder_completions"]), 2)
        self.assertAlmostEqual(row["compute_s"], 0.33)
        self.assertAlmostEqual(row["compute_rtf"], 0.066)
        self.assertAlmostEqual(row["e2e_rtf"], 1.0)  # no unfinished tail work in this script
        # Chunk 0 overruns the 2.1/2.2 s deadlines; chunk 1 overruns 3.1 s.
        self.assertEqual(row["late_feed_count"], 3)
        self.assertAlmostEqual(row["max_feed_lateness_s"], 0.12)
        self.assertTrue(row["fell_behind_audio"])
        self.assertEqual(row["feeds"][0]["scheduled_wall_s"], 0.1)
        self.assertAlmostEqual(row["feeds"][0]["feed_start_wall_s"], 0.1)
        self.assertEqual(row["feeds"][0]["compute_s"], 0.0)
        self.assertEqual(row["eos_finalize_s"], 0.0)

    def test_fast_compute_does_not_fall_behind(self):
        script = [paced.SimChunkSpec(200, ((2, 1, "▁ok"),), enc_s=0.01, dec_s=0.005)]
        row, _ = _run(script, raw=_raw(300))
        self.assertEqual(row["late_feed_count"], 0)
        self.assertLess(row["max_feed_lateness_s"], 1e-12)
        self.assertFalse(row["fell_behind_audio"])
        self.assertAlmostEqual(row["TTFT_wall_s"], 2.015)

    def test_rate_changes_wall_not_token_content_or_audio_time(self):
        script = [
            paced.SimChunkSpec(200, ((2, 11, "▁a"),), enc_s=0.05, dec_s=0.005),
            paced.SimChunkSpec(300, ((18, 12, "▁b"),), enc_s=0.05, dec_s=0.005),
        ]
        one, _ = _run(script, raw=_raw(400), rate=1.0)
        two, _ = _run(script, raw=_raw(400), rate=2.0)
        self.assertEqual(one["committed_token_content"], two["committed_token_content"])
        self.assertEqual(one["committed_text"], two["committed_text"])
        self.assertEqual(one["first_token_audio_t_s"], two["first_token_audio_t_s"])
        self.assertAlmostEqual(one["TTFT_wall_s"], 2.055)
        self.assertAlmostEqual(two["TTFT_wall_s"], 1.055)
        self.assertAlmostEqual(one["first_committed_lag_s"], 2.055 - 0.24)
        self.assertAlmostEqual(two["first_committed_lag_s"], 1.055 - 0.24 / 2.0)
        self.assertAlmostEqual(one["compute_s"], two["compute_s"])
        self.assertAlmostEqual(one["audio_budget_wall_s"], 4.0)
        self.assertAlmostEqual(two["audio_budget_wall_s"], 2.0)

    def test_empty_stream_is_null_not_zero_latency(self):
        row, _ = _run([], raw=_raw(200))
        self.assertIsNone(row["TTFT_wall_s"])
        self.assertIsNone(row["first_token_audio_t_s"])
        self.assertEqual(row["committed_token_lag_s_stats"]["n"], 0)
        self.assertIsNone(row["committed_token_lag_s_stats"]["p50"])
        self.assertEqual(row["committed_text"], "")
        self.assertEqual(row["n_committed_tokens"], 0)

    def test_h14_chunk_zero_is_earlier_then_steady_schedule(self):
        u24, _ = _run(paced.default_sim_script("u24", 600), raw=_raw(600), config="u24")
        h14, _ = _run(paced.default_sim_script("u24h14", 600), raw=_raw(600), config="u24h14")
        self.assertEqual([c["audio_ready_s"] for c in u24["chunks"]], [3.2, 4.48, 5.76])
        self.assertEqual([c["audio_ready_s"] for c in h14["chunks"]], [2.56, 4.48, 5.76])
        self.assertAlmostEqual(u24["TTFT_wall_s"], 3.42)
        self.assertAlmostEqual(h14["TTFT_wall_s"], 2.78)
        self.assertLess(h14["TTFT_wall_s"], u24["TTFT_wall_s"])

    def test_real_adapter_inserts_exact_u24_h14_window_boundaries(self):
        u24 = object.__new__(paced.SessionRawMelAdapter)
        u24.cfg = paced.se.get_stream_config("u24")
        h14 = object.__new__(paced.SessionRawMelAdapter)
        h14.cfg = paced.se.get_stream_config("u24h14")
        self.assertEqual(u24.extra_feed_frames(600), [320, 448, 576])
        self.assertEqual(h14.extra_feed_frames(600), [256, 448, 576])
        # The 256-frame H14 ramp is deliberately retained on steady A24 normalization.
        self.assertEqual((h14.cfg.chunk0_lookahead, h14.cfg.lookahead), (16, 24))

    def test_provisional_and_committed_records_never_mix(self):
        clock = paced.FakeClock(10.0)
        timeline = paced.Timeline(key="m", dataset="test", config="mtkv", rate=1.0,
                                  clock=clock, measurement_label="SIMULATED")
        timeline.begin()
        committed = SimpleNamespace(chunk=0, core=16, T_new=40, enc_s=0.1, dec_s=0.01, tokens=[])
        clock.advance(0.5)
        timeline.note_encoder_done(committed)
        committed.tokens = [SimpleNamespace(index=0, frame=2, token=7, piece="▁real", t_s=0.24)]
        timeline.on_chunk(committed)
        preview = {"kind": "warmup_probe", "tick_E": 10, "enc_s": 0.03, "dec_s": 0.01,
                   "tokens": [{"frame": 1, "token": 99, "piece": "▁preview", "t_s": 0.16, "horizon": 8}]}
        clock.advance(0.25)
        timeline.record_mtkv_tick(preview, stream="provisional", enc_done_wall_s=0.74)
        now = clock.now()
        timeline.record_finish(now, now)
        row = timeline.finalize(raw_mel_frames=100, reset_s=0.0)
        self.assertEqual(row["committed_text"], "real")
        self.assertNotIn("preview", row["committed_text"])
        self.assertEqual(row["n_committed_tokens"], 1)
        self.assertEqual(row["n_provisional_tokens"], 1)
        self.assertEqual(row["provisional_tokens"][0]["horizon"], 8)
        self.assertEqual(row["provisional_measurement_label"], "SIMULATED")
        self.assertAlmostEqual(row["provisional_TTFT_wall_s"], 0.75)
        self.assertNotEqual(row["committed_tokens"][0]["stream"], row["provisional_tokens"][0]["stream"])


class TestPreflightCheckpointAndSchema(unittest.TestCase):
    def test_disk_preflight_hard_floor_and_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "new" / "out.json"
            ok = paced.disk_space_preflight(
                target, usage=lambda _p: SimpleNamespace(free=paced.MIN_FREE_BYTES))
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["required_free_bytes"], 1024**3)
            with self.assertRaises(paced.DiskPreflightError):
                paced.disk_space_preflight(
                    target, usage=lambda _p: SimpleNamespace(free=paced.MIN_FREE_BYTES - 1))
            with self.assertRaises(ValueError):
                paced.disk_space_preflight(target, min_free_bytes=paced.MIN_FREE_CACHED_BYTES - 1)
            cached = paced.disk_space_preflight(
                target, min_free_bytes=paced.MIN_FREE_CACHED_BYTES,
                usage=lambda _p: SimpleNamespace(free=paced.MIN_FREE_CACHED_BYTES))
            self.assertTrue(cached["ok"])
            self.assertEqual(cached["required_free_bytes"], 256 * 1024**2)

    def test_checkpoint_resume_signature_and_truncated_tail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ckpt"
            sig = {"config": "u24", "rate": 1.0}
            ckpt = paced.Checkpoint(root, sig)
            ckpt.append({"row_id": "libri90:a", "key": "a", "TTFT_wall_s": 3.4})
            with ckpt.rows_path.open("a", encoding="utf-8") as f:
                f.write('{"row_id":"truncated"')
            loaded = ckpt.load_rows()
            self.assertEqual(list(loaded), ["libri90:a"])
            resumed = paced.Checkpoint(root, sig)
            self.assertEqual(resumed.load_rows()["libri90:a"]["TTFT_wall_s"], 3.4)
            with self.assertRaises(RuntimeError):
                paced.Checkpoint(root, {"config": "u24h14", "rate": 1.0})

    def test_aggregate_has_83_schema_latency_rtf_and_labels(self):
        row, _ = _run()
        args = paced.parse_args(["--simulate", "--datasets", "simulated", "--rate", "1.0"])
        result = paced.aggregate_rows([row], args, runtime={"ep": "SIMULATED_NO_ORT"},
                                      measurement_label="SIMULATED", planned_n=1)
        for key in ("experiment_id", "track", "timestamp_iso", "git_sha", "git_dirty", "runtime",
                    "config", "dataset", "accuracy", "latency_s", "compute", "gate_verdict", "notes"):
            self.assertIn(key, result)
        self.assertEqual(result["measurement_label"], "SIMULATED")
        self.assertEqual(result["diagnostics"]["measurement_label"], "SIMULATED")
        self.assertAlmostEqual(result["latency_s"]["ttft_p50"], 2.22)
        self.assertAlmostEqual(result["latency_s"]["ttft_p95"], 2.22)
        self.assertEqual(result["latency_s"]["token_lag_p50"], 1.74)
        self.assertEqual(result["latency_s"]["spine_lag_p50"], 1.74)
        self.assertAlmostEqual(result["latency_s"]["inter_token_gap_p50"], 0.445)
        self.assertAlmostEqual(result["latency_s"]["inter_chunk_gap_p50"], 0.89)
        self.assertAlmostEqual(result["compute"]["compute_rtf"], 0.066)
        self.assertAlmostEqual(result["compute"]["e2e_rtf"], 1.0)
        self.assertEqual(result["diagnostics"]["late_feed_count"], 3)
        self.assertEqual(result["diagnostics"]["fell_behind_audio_count"], 1)
        self.assertEqual(result["diagnostics"]["provisional_measurement_label"], "NOT_APPLICABLE")
        self.assertEqual(len(result["utterances"]), 1)
        json.dumps(result, allow_nan=False)

    def test_dry_run_writes_null_schema_without_ort_or_lock(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dry.json"
            argv = ["--simulate", "--datasets", "simulated", "--limit", "1", "--dry-run",
                    "--out-json", str(out)]
            with mock.patch.object(paced, "disk_space_preflight", return_value={"ok": True}), \
                    mock.patch.object(paced, "HeavyLock", side_effect=AssertionError("heavy lock touched")), \
                    mock.patch.object(paced.mtkv, "_ort_version", side_effect=AssertionError("ORT touched")), \
                    mock.patch.object(paced, "build_real_adapter", side_effect=AssertionError("runtime built")):
                self.assertEqual(paced.main(argv), 0)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["measurement_label"], "NOT_MEASURED")
            self.assertIsNone(result["latency_s"]["ttft_p50"])
            self.assertIsNone(result["latency_s"]["token_lag_p50"])
            self.assertIsNone(result["compute"]["e2e_rtf"])
            self.assertEqual(result["runtime"]["ep"], "NOT_RUN_NO_ORT")
            self.assertEqual(result["diagnostics"]["planned_utterances"], 1)
            self.assertTrue(result["config"]["simulation"])

    def test_real_main_builds_runtime_only_inside_guard(self):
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

        raw = _raw(100)
        work = [("simulated", {"key": "x", "raw_mel": raw, "dur_s": 1.0, "is_normalized": False})]

        def build(_args):
            events.append("build")
            self.assertEqual(events, ["enter", "build"])
            return paced.SimulatedRawMelAdapter([]), {"ort_version": None, "cold_start_s": 0.0}

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "real.json"
            argv = ["--config", "u24", "--datasets", "unused", "--rate", "1000", "--out-json", str(out)]
            with mock.patch.object(paced, "disk_space_preflight", return_value={"ok": True}), \
                    mock.patch.object(paced, "load_work_items", return_value=work), \
                    mock.patch.object(paced, "HeavyLock", DummyLock), \
                    mock.patch.object(paced, "build_real_adapter", side_effect=build):
                self.assertEqual(paced.main(argv), 0)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["measurement_label"], "MEASURED")
            self.assertEqual(events, ["enter", "build", "exit"])


if __name__ == "__main__":
    unittest.main()
