"""Pure unit tests for Exp 3A exact-cone scaffolding (no ORT/model inference)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp3a_exact_cone as e3  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


class Exp3AGeometryTests(unittest.TestCase):
    def test_default_geometry_and_conv_cone_claims(self):
        specs = e3.parse_geometries(e3.DEFAULT_GEOMETRIES)
        self.assertEqual([(s.name, s.E, s.T_max) for s in specs],
                         [("q32a96", 128, 256), ("q16a96", 112, 240),
                          ("q24a48", 72, 200), ("u24", 40, 168)])
        self.assertTrue(specs[0].full_24_layer_cone)
        self.assertTrue(specs[1].full_24_layer_cone)
        self.assertFalse(specs[2].full_24_layer_cone)
        self.assertEqual(specs[2].clean_conv_layers, 12)
        self.assertEqual(specs[3].clean_conv_layers, 6)
        self.assertTrue(specs[3].control)
        with self.assertRaises(ValueError):
            e3.parse_geometries("q32a96,q32a96")
        with self.assertRaises(ValueError):
            e3.parse_geometries("not-a-geometry")

    def test_normalizer_release_delta_zero_and_actual_release(self):
        for spec in e3.parse_geometries(e3.DEFAULT_GEOMETRIES):
            with self.subTest(geometry=spec.name):
                deltas = e3.normalizer_release_deltas(spec.core_q, spec.lookahead, n_chunks=8)
                self.assertEqual(deltas, [0] * 8)
                bounds, base, block = se.RunningNormalizer.geometry_schedule(spec.core_q, spec.lookahead)
                self.assertEqual(base, se.SUBSAMPLE * spec.E)
                self.assertEqual(bounds[-1], base)
                self.assertEqual(block, math.gcd(se.SUBSAMPLE * spec.core_q, 128))
                rng = np.random.default_rng(100 + spec.core_q)
                n_chunks = 3
                raw = rng.normal(size=(se.N_MELS, se.SUBSAMPLE * (n_chunks * spec.core_q + spec.lookahead)))
                raw = raw.astype(np.float32)
                norm = se.RunningNormalizer()
                norm.set_encoder_geometry(spec.core_q, spec.lookahead)
                prev = total = 0
                for c in range(n_chunks):
                    end = se.SUBSAMPLE * ((c + 1) * spec.core_q + spec.lookahead)
                    total += norm.update(raw[:, prev:end]).shape[1]
                    self.assertEqual(total, end)
                    self.assertEqual(norm.count, end)
                    self.assertEqual(norm._pending.shape[1], 0)
                    prev = end

    def test_cache_feasibility_and_q24_pin_edge(self):
        reports = {s.name: e3.validate_geometry(s) for s in e3.parse_geometries(e3.DEFAULT_GEOMETRIES)}
        self.assertEqual([reports[n]["T_max"] for n in ("q32a96", "q16a96", "q24a48", "u24")],
                         [256, 240, 200, 168])
        for name, report in reports.items():
            self.assertLessEqual(report["T_max"], se.LINPOS_MAX_T_TOTAL, name)
            self.assertEqual(report["normalizer"]["delta_norm_max_abs"], 0)
            self.assertIsNone(report["linpos_policy"]["pin_base"])
            self.assertEqual(report["linpos_policy"]["slice_lru"], 1)
            self.assertEqual(report["linpos_policy"]["single_max_bytes"], e3.linpos_full_bytes(report["T_max"]))
        self.assertNotIn(200, e3.default_pin_grid(e3.GEOMETRIES["q24a48"]))
        self.assertEqual(e3.default_pin_grid(e3.GEOMETRIES["q24a48"]), [72, 96, 120, 144, 168, 192])
        self.assertIn(256, e3.default_pin_grid(e3.GEOMETRIES["q32a96"]))
        self.assertIn(240, e3.default_pin_grid(e3.GEOMETRIES["q16a96"]))

    def test_a96_is_feasible_but_absolute_relpos_limit_is_enforced(self):
        # No static A=96 cap exists in StatefulParakeetEncoder; these geometries validate.
        for name in ("q32a96", "q16a96", "q24a48"):
            self.assertTrue(e3.validate_geometry(e3.GEOMETRIES[name])["T_max"] <= 5000)
        self.assertTrue(e3.whole_file_feasibility(5000)["ok"])
        too_long = e3.whole_file_feasibility(5001)
        self.assertFalse(too_long["ok"])
        self.assertIn("refuses", too_long["reason"])
        bad = e3.GeometrySpec("bad", 1, 5000)
        with self.assertRaisesRegex(ValueError, "exceeds LINPOS_MAX_T_TOTAL"):
            e3.validate_geometry(bad)
        with self.assertRaises(ValueError):
            e3.validate_geometry(e3.GeometrySpec("unsafe", 16, 16))

    def test_q_specific_graph_cache_and_per_geometry_directories(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "encoder.onnx"
            src.write_bytes(b"not-an-onnx-model; filename contract only")
            contract = e3.graph_cache_contract(src, Path(td) / "cache")
            self.assertTrue(contract["q_changes_filename"])
            self.assertIn("la16", Path(contract["q16_file"]).name)
            self.assertIn("la32", Path(contract["q32_file"]).name)
            self.assertIn("lookahead_q", contract["evidence"])
            for name in e3.DEFAULT_GEOMETRIES:
                self.assertEqual(e3.geometry_cache_dir(Path(td) / "cache", e3.GEOMETRIES[name]).name, name)


class Exp3ADiskTests(unittest.TestCase):
    def test_disk_preflight_exact_boundary_and_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "missing" / "nested" / "q32a96"
            seen = []

            def usage(path):
                seen.append(path)
                return SimpleNamespace(free=e3.MIN_FREE_BYTES)

            ok = e3.disk_space_preflight(target, usage=usage)
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["free_bytes"], e3.MIN_FREE_BYTES)
            self.assertEqual(ok["probe_path"], str(Path(td).resolve()))
            self.assertEqual(seen, [str(Path(td).resolve())])

            with self.assertRaisesRegex(e3.DiskPreflightError, "refused Exp 3A"):
                e3.disk_space_preflight(target, usage=lambda _p: SimpleNamespace(free=e3.MIN_FREE_BYTES - 1))

    def test_disk_preflight_floor_cannot_be_lowered(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                e3.disk_space_preflight(td, min_free_bytes=e3.MIN_FREE_BYTES - 1,
                                        usage=lambda _p: SimpleNamespace(free=10**12))


class Exp3AMetricTests(unittest.TestCase):
    def test_hidden_comparison_exact_zero_and_relative_error(self):
        whole = np.array([[1.0, 0.0], [0.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        same = e3.hidden_cosine_rel_l2(whole, whole)
        self.assertEqual(same["cosine_mean"], 1.0)
        self.assertEqual(same["cosine_min"], 1.0)
        self.assertEqual(same["rel_l2_max"], 0.0)
        self.assertEqual(same["max_abs"], 0.0)
        changed = whole.copy()
        changed[2, 0] = 1.0
        got = e3.hidden_cosine_rel_l2(changed, whole)
        self.assertAlmostEqual(got["rel_l2_mean"], 0.5 / 3.0)
        self.assertEqual(got["max_abs"], 1.0)
        pooled = e3.pool_hidden_metrics([same, got])
        self.assertEqual(pooled["n_rows"], 6)
        self.assertAlmostEqual(pooled["cosine_mean"], 1.0)  # positive scaling preserves cosine
        with self.assertRaises(ValueError):
            e3.hidden_cosine_rel_l2(whole[:1], whole[:2])

    def test_per_chunk_blank_and_token_metrics(self):
        chunks = [
            {"n_tokens": 2, "n_joins": 4, "n_blank_joins": 2, "speech_active": True, "p_blank_mean": 0.5},
            {"n_tokens": 0, "n_joins": 2, "n_blank_joins": 2, "speech_active": True, "p_blank_mean": 1.0},
            {"n_tokens": 0, "n_joins": 1, "n_blank_joins": 0, "speech_active": False, "p_blank_mean": None},
            {"n_tokens": 0, "n_joins": 2, "n_blank_joins": 2, "speech_active": True, "p_blank_mean": 1.0},
        ]
        got = e3.chunk_metrics(chunks)
        self.assertEqual(got["n_chunks"], 4)
        self.assertEqual(got["n_tokens"], 2)
        self.assertEqual(got["n_joins"], 9)
        self.assertEqual(got["n_blank_joins"], 6)
        self.assertEqual(got["zero_token_chunks"], 3)
        self.assertEqual(got["speech_active_zero_token_chunks"], 2)
        self.assertEqual(got["max_speech_active_zero_run"], 1)  # non-speech chunk breaks the run
        self.assertAlmostEqual(got["p_blank_mean_join_weighted"], (2.0 + 2.0 + 2.0) / 8.0)


class Exp3AGateTests(unittest.TestCase):
    def complete_summary(self, spec):
        return {
            "n_utts": 2, "paired_control_complete": True,
            "known_collapse_clip_coverage": 2, "known_collapse_count": 0,
            "new_collapse_count_vs_u24": 0, "wer_drift_vs_u24_pp": 0.02,
            "enc_rtf": 0.20 if spec.name == "q32a96" else (0.34 if spec.name == "q16a96" else 0.15),
            "n_exact_cone_full_chunks": 4 if spec.full_24_layer_cone else 0,
            "known_hidden_clip_coverage": 2 if spec.full_24_layer_cone else 0,
            "hidden_known_collapse_clips": {"cosine_mean": 0.97 if spec.full_24_layer_cone else None},
            "whole_n": 2 if spec.name == "q32a96" else 0,
            "stream_minus_whole_wer_pp": 0.05 if spec.name == "q32a96" else None,
        }

    def test_pass_requires_complete_scoped_evidence(self):
        for name in ("q32a96", "q16a96", "q24a48"):
            spec = e3.GEOMETRIES[name]
            verdict = e3.evaluate_geometry_gate(spec, self.complete_summary(spec))
            with self.subTest(geometry=name):
                self.assertEqual(verdict["gate_verdict"], "PASS")
                self.assertTrue(all(verdict["pass_criteria"].values()))
                self.assertFalse(any(verdict["kill_criteria"].values()))

    def test_missing_evidence_is_diagnostic_not_pass_or_kill(self):
        spec = e3.GEOMETRIES["q32a96"]
        summary = self.complete_summary(spec)
        summary["whole_n"] = 0
        summary["stream_minus_whole_wer_pp"] = None
        summary["known_hidden_clip_coverage"] = 0
        summary["hidden_known_collapse_clips"] = {"cosine_mean": None}
        verdict = e3.evaluate_geometry_gate(spec, summary)
        self.assertEqual(verdict["gate_verdict"], "DIAGNOSTIC")
        self.assertFalse(verdict["pass_criteria"]["q32_offline_gap_le_0_08pp"])
        self.assertFalse(verdict["pass_criteria"]["u5_final_cos_ge_0_96_on_known_clips"])
        self.assertFalse(any(verdict["kill_criteria"].values()))

    def test_known_collapse_is_hard_kill(self):
        spec = e3.GEOMETRIES["q32a96"]
        summary = self.complete_summary(spec)
        summary["known_collapse_count"] = 1
        verdict = e3.evaluate_geometry_gate(spec, summary)
        self.assertEqual(verdict["gate_verdict"], "KILL")
        self.assertTrue(verdict["kill_criteria"]["known_collapse_clip_collapsed"])

    def test_new_collapse_wer_drift_and_rtf_are_hard_kills(self):
        spec = e3.GEOMETRIES["q32a96"]
        for field, value, kill_name in (
            ("new_collapse_count_vs_u24", 1, "new_collapse_vs_u24"),
            ("wer_drift_vs_u24_pp", 0.080001, "wer_drift_vs_u24_gt_0_08pp"),
            ("enc_rtf", 0.240001, "enc_rtf_above_ceiling"),
        ):
            with self.subTest(field=field):
                summary = self.complete_summary(spec)
                summary[field] = value
                verdict = e3.evaluate_geometry_gate(spec, summary)
                self.assertEqual(verdict["gate_verdict"], "KILL")
                self.assertTrue(verdict["kill_criteria"][kill_name])

    def test_measured_u5_cos_and_offline_gap_failures_kill(self):
        spec = e3.GEOMETRIES["q32a96"]
        summary = self.complete_summary(spec)
        summary["hidden_known_collapse_clips"]["cosine_mean"] = 0.959
        verdict = e3.evaluate_geometry_gate(spec, summary)
        self.assertEqual(verdict["gate_verdict"], "KILL")
        self.assertTrue(verdict["kill_criteria"]["u5_final_cos_below_0_96"])
        summary = self.complete_summary(spec)
        summary["stream_minus_whole_wer_pp"] = 0.081
        verdict = e3.evaluate_geometry_gate(spec, summary)
        self.assertEqual(verdict["gate_verdict"], "KILL")
        self.assertTrue(verdict["kill_criteria"]["q32_offline_gap_above_0_08pp"])

    def test_control_never_self_promotes(self):
        verdict = e3.evaluate_geometry_gate(e3.GEOMETRIES["u24"], {})
        self.assertEqual(verdict["gate_verdict"], "DIAGNOSTIC")
        self.assertEqual(verdict["role"], "U24_CONTROL")


class Exp3ACheckpointAndSchemaTests(unittest.TestCase):
    def test_summary_pairs_u24_and_deduplicates_known_clip_identities(self):
        def row(dataset, key, geometry, set_name, idx, edits, collapsed=False):
            return {
                "dataset": dataset, "key": key, "geometry": geometry, "set": set_name, "idx": idx,
                "dur_s": 10.0, "enc_s": 2.0, "dec_s": 0.2, "wall_s": 3.0,
                "committed_wer": {"edits": edits, "penalty": 0, "words": 10},
                "collapsed": collapsed, "empty": False, "loop_4gram": False,
                "chunks": [], "whole": None,
            }

        variant = [
            # Same acoustic known clip under canary/long27 aliases counts once for the known gate.
            row("canaries", "known:1455", "q32a96", "test-other", 1455, 1, True),
            row("long27", "known:1455", "q32a96", "test-other", 1455, 1, True),
            row("canaries", "known:1790", "q32a96", "test-clean", 1790, 1),
        ]
        control = [
            row("canaries", "known:1455", "u24", "test-other", 1455, 0),
            row("long27", "known:1455", "u24", "test-other", 1455, 0),
            row("canaries", "known:1790", "u24", "test-clean", 1790, 2),
        ]
        summary = e3.summarize_geometry(e3.GEOMETRIES["q32a96"], variant, control)
        self.assertEqual(summary["paired_control_n"], 3)
        self.assertEqual(summary["known_collapse_clip_coverage"], 2)
        self.assertEqual(summary["known_collapse_count"], 1)
        self.assertEqual(summary["collapse_count"], 2)
        self.assertEqual(summary["control_collapse_count_paired"], 0)
        self.assertEqual(summary["new_collapse_count_vs_u24"], 2)
        self.assertEqual(summary["wer_percent"], 10.0)       # 3 edits / 30 words
        self.assertAlmostEqual(summary["control_wer_percent"], 20.0 / 3.0, places=5)  # 2 edits / 30 words
        self.assertAlmostEqual(summary["wer_drift_vs_u24_pp"], 10.0 - 20.0 / 3.0, places=5)

    def test_checkpoint_resume_and_torn_tail(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt"
            sig = {"experiment": "exp3a", "rows": [1, 2]}
            ckpt = e3.RowCheckpoint(path, sig)
            ckpt.append({"row_id": "canaries:known:1455:q32a96", "value": 7})
            with ckpt.rows_path.open("a", encoding="utf-8") as handle:
                handle.write('{"row_id":"torn"')
            loaded = ckpt.load_rows()
            self.assertEqual(loaded["canaries:known:1455:q32a96"]["value"], 7)
            self.assertNotIn("torn", loaded)
            resumed = e3.RowCheckpoint(path, sig)
            self.assertEqual(len(resumed.load_rows()), 1)
            with self.assertRaisesRegex(RuntimeError, "different run signature"):
                e3.RowCheckpoint(path, {**sig, "with_offline": True})

    def test_error_result_retains_mandatory_83_schema(self):
        with tempfile.TemporaryDirectory() as td:
            anchor = Path(td) / "anchor.json"
            anchor.write_text(json.dumps({
                "combined": {"whisper_proxy": {"pooled_wer": 0.02447066826655077}},
                "splits": {
                    "test-clean": {"whisper_proxy": {"pooled_wer": 0.016943396226415094}},
                    "test-other": {"whisper_proxy": {"pooled_wer": 0.0320205900721031}},
                },
            }), encoding="utf-8")
            args = SimpleNamespace(threads=2, datasets="canaries", with_offline=False,
                                   offline_anchor=str(anchor), ckpt_dir=str(Path(td) / "ckpt"),
                                   _run_rows=0, _resumed_rows=0)
            result = e3._error_result([e3.GEOMETRIES["q32a96"], e3.GEOMETRIES["u24"]], args, "stop")
            required = {"experiment_id", "track", "timestamp_iso", "git_sha", "git_dirty", "runtime",
                        "config", "dataset", "accuracy", "latency_s", "compute", "gate_verdict", "notes"}
            self.assertTrue(required.issubset(result))
            self.assertEqual(result["experiment_id"], e3.EXPERIMENT_ID)
            self.assertEqual(result["gate_verdict"], "BLOCKED")
            self.assertEqual(result["diagnostics"]["error"], "stop")
            self.assertAlmostEqual(result["accuracy"]["offline_anchor_wer"], 2.447066826655077)
            self.assertEqual(result["accuracy"]["fallback_count"], 0)
            self.assertEqual(result["accuracy"]["rescue_count"], 0)
            self.assertIn("geometries", result["diagnostics"])


if __name__ == "__main__":
    unittest.main()
