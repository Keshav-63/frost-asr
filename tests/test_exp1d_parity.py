"""Pure tests for Exp 1D.1 harness arguments, parity, and aggregation; no ORT/model/lock."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1d_parity as exp  # noqa: E402


def _request(t, *, hit=False, compute_ms=0.0):
    return {
        "T_total": int(t), "hit": bool(hit), "miss": not bool(hit),
        "compute_ms": float(compute_ms), "get_wall_ms": float(compute_ms) + 0.01,
        "entries_after": 1,
    }


def _call(t=40, *, e=40, past=0, prefix_ms=0.0, value=1.0, sequence="mtkv", requests=None):
    if requests is None:
        requests = [_request(t, compute_ms=prefix_ms)] if prefix_ms else []
    core = min(16, e)
    return {
        "call": 0, "sequence": sequence, "chunk": 0,
        "kind": "zero_halo", "core": core, "E": int(e), "T_total": int(t),
        "past_len": int(past), "past_len_after": min(128, past + core),
        "emitted_before": 0, "emitted_after": core, "sub_start": 0,
        "halo_scale": 0.0, "shape": [core, 4],
        "enc_ms": 10.0 + float(prefix_ms), "runner_wall_ms": 11.0 + float(prefix_ms),
        "linpos_prefix_ms": float(prefix_ms),
        "linpos_get_wall_ms": sum(float(r["get_wall_ms"]) for r in requests),
        "linpos_requests": copy.deepcopy(requests),
        "io_delta": {k: 0 for k in exp.IO_COUNTERS},
        "frames": np.full((core, 4), np.float32(value), dtype=np.float32),
    }


def _route(name, calls, ids=(2, 5, 9)):
    return {
        "name": name, "calls": list(calls), "committed_ids": list(ids),
        "committed_pieces": [str(i) for i in ids], "committed_text": " ".join(str(i) for i in ids),
    }


def _runtime_snapshot(rss=1000.0):
    return {
        "linpos": {}, "relpos_slice": {}, "relpos_trim": {},
        "iobinding": {k: 0 for k in exp.IO_COUNTERS},
        "rss_mb": rss, "peak_rss_mb": rss + 100.0,
    }


def _public_arm(name, route_calls, requests):
    routes = {}
    for route, calls in route_calls.items():
        routes[route] = {"summary": exp.summarize_calls(calls)}
    all_calls = [c for calls in route_calls.values() for c in calls]
    summary = exp.summarize_calls(all_calls)
    # Use the explicit request set to make aggregation fixtures concise and deterministic.
    summary["linpos"] = exp.summarize_requests(requests)
    for route in routes.values():
        route["summary"]["linpos"] = exp.summarize_requests(requests)
    return {
        "name": name, "wall_s": 2.0, "summary": summary, "routes": routes,
        "runtime_end": _runtime_snapshot(1100.0 if name == "single_max" else 1000.0),
    }


def _completed_row(*, frame_delta=0.0, token_change=False, direct_ok=True):
    comparisons = {}
    route_calls = {}
    for route in exp.ROUTES:
        default_calls = [_call(40, prefix_ms=30.0, sequence=route)]
        single_calls = [_call(40, prefix_ms=20.0, value=1.0 + frame_delta, sequence=route,
                              requests=[_request(exp.T_MAX, compute_ms=20.0)])]
        default_ids = (2, 5, 9)
        single_ids = (2, 5, 8) if token_change else default_ids
        comparisons[route] = exp.compare_sequences(
            _route(route, default_calls, default_ids), _route(route, single_calls, single_ids),
        )
        route_calls[route] = default_calls
    default_requests = [_request(40, compute_ms=30.0), _request(56, compute_ms=30.0)]
    single_requests = [_request(exp.T_MAX, compute_ms=20.0, hit=True)]
    direct = {
        "ok": bool(direct_ok), "T_total_exercised": [40], "T_6_7_exercised": False,
        "T_6_7_direct_compute": None, "small_T_exercised": [],
        "beyond_T_max_exercised": [], "violations": [] if direct_ok else [{"reason": "fixture"}],
    }
    return {
        "key": "canaries:known:258", "item_key": "known:258", "dataset": "canaries",
        "dur_s": 10.0, "raw_mel_frames": 1000, "label": "MEASURED",
        "exact": all(c["exact"] for c in comparisons.values()) and direct_ok,
        "comparisons": comparisons, "direct_fallback": direct,
        "coverage": exp.geometry_coverage(route_calls["mtkv"]),
        "arms": {
            "default": _public_arm("default", route_calls, default_requests),
            "single_max": _public_arm("single_max", route_calls, single_requests),
        },
    }


class TestExp1DParityPure(unittest.TestCase):
    def test_cli_defaults_cover_canaries_and_three_libri90(self):
        args = exp.parse_args([])
        datasets, keys = exp.validate_args(args)
        self.assertEqual(datasets, ["canaries", "libri90"])
        self.assertEqual(keys, [])
        self.assertEqual(args.out_json, "results/exp1d_relpos_parity.json")
        self.assertIsNone(exp.dataset_limit(args, "canaries"))
        self.assertEqual(exp.dataset_limit(args, "libri90"), 3)

    def test_cli_limit_keys_ckpt_out_and_validation(self):
        args = exp.parse_args([
            "--datasets", "canaries", "--keys", "known:258,test-clean:1630", "--limit", "2",
            "--ckpt-dir", "ckpt", "--out-json", "out.json",
        ])
        datasets, keys = exp.validate_args(args)
        self.assertEqual(datasets, ["canaries"])
        self.assertEqual(keys, ["known:258", "test-clean:1630"])
        self.assertEqual(exp.dataset_limit(args, "libri90"), 2)
        self.assertEqual(args.ckpt_dir, "ckpt")
        self.assertEqual(args.out_json, "out.json")
        with self.assertRaisesRegex(ValueError, "--keys requires"):
            exp.validate_args(exp.parse_args(["--keys", "known:258"]))
        with self.assertRaises(ValueError):
            exp.validate_args(exp.parse_args(["--limit", "-1"]))

    def test_shared_runtime_components_and_identical_graph_geometry(self):
        self.assertIs(exp.HeavyLock, exp.mtkv.HeavyLock)
        self.assertTrue(issubclass(exp.ObservedMTKVEncoder, exp.mtkv.MTKVEncoder))
        self.assertEqual(exp.GRAPH_OPTS, tuple(exp.se.DEFAULT_GRAPH_OPTS) + ("conv_halo",))
        self.assertIn("linpos_cache", exp.GRAPH_OPTS)
        self.assertIn("linpos_pt", exp.GRAPH_OPTS)
        self.assertIn("conv_halo", exp.GRAPH_OPTS)
        self.assertEqual(exp.T_MAX, 168)

    def test_dataset_qualified_row_ids_avoid_canary_libri_collision(self):
        self.assertEqual(exp.row_id("canaries", "test-clean:1630"), "canaries:test-clean:1630")
        self.assertEqual(exp.row_id("libri90", "test-clean:1630"), "libri90:test-clean:1630")
        self.assertNotEqual(exp.row_id("canaries", "x"), exp.row_id("libri90", "x"))

    def test_compare_sequences_is_zero_tolerance_and_measures_savings(self):
        a = _route("mtkv", [_call(40, prefix_ms=30.0)])
        b = _route("mtkv", [_call(40, prefix_ms=20.0, requests=[_request(168, compute_ms=20.0)])])
        result = exp.compare_sequences(a, b)
        self.assertTrue(result["exact"])
        self.assertTrue(result["core_frames_bit_exact"])
        self.assertEqual(result["maxabs_core_frames"], 0.0)
        self.assertEqual(result["chunks"][0]["core_frame_maxabs"], 0.0)
        self.assertEqual(result["chunks"][0]["linpos_prefix_ms_saved"], 10.0)
        self.assertTrue(result["committed_token_equal"])

    def test_compare_sequences_rejects_tiny_frame_difference_and_token_change(self):
        a = _route("u24", [_call(168, e=40, past=128, sequence="u24")], ids=(1, 2))
        b = _route("u24", [_call(168, e=40, past=128, sequence="u24", value=np.nextafter(np.float32(1.0), np.float32(2.0)))], ids=(1, 3))
        result = exp.compare_sequences(a, b)
        self.assertFalse(result["exact"])
        self.assertFalse(result["core_frames_bit_exact"])
        self.assertFalse(result["committed_token_equal"])
        self.assertGreater(result["maxabs_core_frames"], 0.0)
        self.assertEqual(result["n_token_diffs"], 1)

    def test_compare_sequences_rejects_geometry_count_and_shape_changes(self):
        a = _route("mtkv", [_call(40), _call(56, past=16)])
        b = _route("mtkv", [_call(40)])
        missing = exp.compare_sequences(a, b)
        self.assertFalse(missing["core_frames_bit_exact"])
        self.assertEqual(missing["chunks"][-1]["reason"], "chunk_count_mismatch")
        changed = _call(40, e=20)
        changed["T_total"] = 40  # deliberately inconsistent geometry must be caught
        geometry = exp.compare_sequences(_route("mtkv", [_call(40)]), _route("mtkv", [changed]))
        self.assertFalse(geometry["exact"])
        self.assertFalse(geometry["chunks"][0]["geometry_equal"])

    def test_direct_fallback_accepts_t6_t7_and_one_pmax_acquisition(self):
        calls = [
            _call(6, e=6, requests=[_request(6, compute_ms=2.0)]),
            _call(7, e=7, requests=[_request(7, compute_ms=2.0)]),
            _call(10, e=10, requests=[_request(168, compute_ms=30.0)]),
            _call(168, e=40, past=128, requests=[]),
        ]
        report = exp.direct_fallback_report(calls)
        self.assertTrue(report["ok"], report["violations"])
        self.assertTrue(report["T_6_7_exercised"])
        self.assertTrue(report["T_6_7_direct_compute"])
        self.assertEqual(report["small_T_exercised"], [6, 7])

    def test_direct_fallback_rejects_unsafe_t6_t7_slice(self):
        calls = [_call(7, e=7, requests=[_request(168, compute_ms=30.0)])]
        report = exp.direct_fallback_report(calls)
        self.assertFalse(report["ok"])
        self.assertFalse(report["T_6_7_direct_compute"])
        self.assertEqual(report["violations"][0]["reason"], "required_direct_compute")

    def test_single_max_protocol_rejects_in_range_direct_projection(self):
        calls = [_call(156, e=28, past=128, requests=[_request(156, compute_ms=7.0)])]
        report = exp.direct_fallback_report(calls)
        self.assertFalse(report["ok"])
        self.assertEqual(report["violations"][0]["reason"], "in_range_chunk_bypassed_single_max")

    def test_request_aggregation_counts_hits_misses_and_by_t(self):
        summary = exp.summarize_requests([
            _request(40, compute_ms=5.0), _request(40, hit=True),
            _request(156, compute_ms=7.0), _request(168, compute_ms=30.0),
        ])
        self.assertEqual(summary["requests"], 4)
        self.assertEqual(summary["hits"], 1)
        self.assertEqual(summary["misses"], 3)
        self.assertEqual(summary["compute_ms"], 42.0)
        self.assertEqual(summary["by_T_total"]["40"]["hits"], 1)
        merged = exp.sum_request_summaries([summary, exp.summarize_requests([_request(40, compute_ms=2.0)])])
        self.assertEqual(merged["requests"], 5)
        self.assertEqual(merged["misses"], 4)
        self.assertEqual(merged["by_T_total"]["40"]["requests"], 3)

    def test_aggregate_pass_and_measured_prefix_elimination(self):
        args = exp.parse_args([])
        result = exp.aggregate_rows([_completed_row()], args, {"threads": 2, "ort_version": None}, run_rows=1)
        self.assertEqual(result["gate_verdict"], "PASS")
        self.assertTrue(result["accuracy"]["commit_exact_vs_u24"])
        elimination = result["diagnostics"]["prefix_miss_elimination"]
        self.assertEqual(elimination["label"], "MEASURED")
        self.assertEqual(elimination["default_misses"], 4)  # two requests repeated in each route fixture
        self.assertEqual(elimination["single_max_misses"], 0)
        self.assertEqual(elimination["misses_eliminated"], 4)
        saved = result["diagnostics"]["linpos_prefix_ms_saved"]
        self.assertEqual(saved["label"], "MEASURED")
        self.assertEqual(saved["per_chunk_ms_saved"]["n"], 2)
        self.assertEqual(saved["per_chunk_ms_saved"]["mean"], 10.0)
        self.assertEqual(result["diagnostics"]["maxabs_core_frames"], 0.0)
        # Checkpoint/result rows contain diagnostics only, never numpy frame arrays.
        json.dumps(result, ensure_ascii=False, default=exp.mtkv._json_default)

    def test_gate_fails_for_frames_tokens_and_direct_fallback(self):
        args = exp.parse_args([])
        for row in (
            _completed_row(frame_delta=1e-7),
            _completed_row(token_change=True),
            _completed_row(direct_ok=False),
        ):
            with self.subTest(exact=row["exact"]):
                result = exp.aggregate_rows([row], args, {})
                self.assertEqual(result["gate_verdict"], "FAIL")
                self.assertFalse(result["accuracy"]["commit_exact_vs_u24"])

    def test_empty_aggregate_is_not_pass_and_mandatory_schema_is_mirrored(self):
        result = exp.aggregate_rows([], exp.parse_args([]), {})
        self.assertEqual(result["gate_verdict"], "DIAGNOSTIC")
        mandatory = {
            "experiment_id", "track", "timestamp_iso", "git_sha", "git_dirty", "runtime", "config",
            "dataset", "accuracy", "latency_s", "compute", "gate_verdict", "notes",
        }
        self.assertTrue(mandatory.issubset(result))
        self.assertEqual(result["diagnostics"]["label"], "NOT_MEASURED")
        self.assertEqual(result["diagnostics"]["prefix_miss_elimination"]["label"], "NOT_MEASURED")


if __name__ == "__main__":
    unittest.main()
