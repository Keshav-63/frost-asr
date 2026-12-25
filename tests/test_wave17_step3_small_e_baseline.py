"""Pure tests for experiments/wave17_step3_small_e_baseline.py.

No ONNX Runtime session/inference, no real model weights, no heavy_eval.lock,
no network and no wall-clock sleeps.  All encoder/TDT objects used here are
synthetic in-memory fakes; OASR/raw-HF/legacy scoring exercises the shared
evaluation-contract helpers on short synthetic texts only.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from experiments import wave17_eval_contract as eval_contract  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402

try:  # Step-4 contract integration test (no ORT at import)
    from experiments import exp32_jmt_fir as jmt
except Exception:  # pragma: no cover
    jmt = None


def fake_wn(text: str) -> str:
    cleaned = "".join(ch.lower() if (ch.isalnum() or ch.isspace()) else " " for ch in (text or ""))
    return " ".join(cleaned.split())


def synthetic_inputs():
    held_libri = [{"set": "test-clean", "idx": i, "ref": f"clean {i}", "dur_s": 1.0}
                  for i in (0, 43, 86, 258, 319, 1008, 1533, 1701, 567, 1029, 1455, 1790)]
    held_libri += [{"set": "test-other", "idx": i, "ref": f"other {i}", "dur_s": 1.0}
                   for i in (5, 2702)]
    held_long = [
        {"set": "test-clean", "idx": 258, "ref": "long 258", "dur_s": 2.0, "key": "known:258"},
        {"set": "test-clean", "idx": 1008, "ref": "long 1008", "dur_s": 2.0, "key": "known:1008"},
        {"set": "test-clean", "idx": 319, "ref": "long 319", "dur_s": 2.0, "key": "test-clean_long:319"},
        {"set": "test-other", "idx": 354, "ref": "long 354", "dur_s": 2.0, "key": "test-other_long:354"},
    ]
    return {
        "libri_meta": held_libri, "long_meta": held_long,
        "clean_idxs": list(range(420)), "other_idxs": list(range(1000, 1420)),
        "canary_keys": ["known:258", "known:1008", "test-clean_long:319", "test-other_long:354",
                        "test-clean:0", "test-other:5", "test-other:2702"],
    }


def manifest_and_held(seed=s3.DEFAULT_SPLIT_SEED):
    inputs = synthetic_inputs()
    man = s3.build_split_manifest(inputs, seed=seed)
    held = s3.locked_held_out_pairs(inputs["libri_meta"], inputs["long_meta"],
                                    inputs["canary_keys"])
    return man, held, inputs


def dev_pairs(manifest):
    return [tuple(p) for p in manifest["splits"]["dev_screen"]]


@pytest.fixture(scope="module")
def manifest():
    man, _, _ = manifest_and_held()
    return man


# ---------------------------------------------------------------------------
# split discipline
# ---------------------------------------------------------------------------
def test_split_exact_stage_sizes_nested_and_deterministic():
    man, held, _ = manifest_and_held()
    assert {k: len(v) for k, v in man["splits"].items()} == {
        "calib_train": 20, "calib_dev": 10, "dev_screen": 30}
    assert {k: len(v) for k, v in man["split_book"].items()} == {
        "calib_train": 180, "calib_dev": 40, "dev_screen": 30}
    for k in ("calib_train", "calib_dev", "dev_screen"):
        assert man["split_book"][k][:len(man["splits"][k])] == man["splits"][k]
    dev = s3.normalize_pairs(man["splits"]["dev_screen"])
    assert sum(1 for sp, _ in dev if sp == "test-clean") == 20
    assert sum(1 for sp, _ in dev if sp == "test-other") == 10
    # nested stage-1 / stage-2 stratification
    train = s3.normalize_pairs(man["split_book"]["calib_train"])
    assert (sum(1 for sp, _ in train[:20] if sp == "test-clean"), 10) == (10, 10)
    assert (sum(1 for sp, _ in train[:60] if sp == "test-clean"), 30) == (30, 30)
    assert (sum(1 for sp, _ in train if sp == "test-clean"), 90) == (90, 90)
    devl = s3.normalize_pairs(man["split_book"]["calib_dev"])
    assert sum(1 for sp, _ in devl[:10] if sp == "test-clean") == 5
    assert sum(1 for sp, _ in devl[:20] if sp == "test-clean") == 10
    assert sum(1 for sp, _ in devl if sp == "test-clean") == 20
    # pairwise disjoint and locked-excluded
    sets = {k: set(s3.normalize_pairs(man["split_book"][k]))
            for k in ("calib_train", "calib_dev", "dev_screen")}
    assert not (sets["calib_train"] & sets["calib_dev"])
    assert not (sets["calib_train"] & sets["dev_screen"])
    assert not (sets["calib_dev"] & sets["dev_screen"])
    for k, s in sets.items():
        assert not (s & held), f"{k} leaks locked_eval"
    assert not (set(s3.normalize_pairs(man["splits"]["dev_screen"])) & held)
    # deterministic re-draw
    assert s3.build_split_manifest(synthetic_inputs(), seed=s3.DEFAULT_SPLIT_SEED)["split_book"] == man["split_book"]
    # different seed changes the draw
    other = s3.build_split_manifest(synthetic_inputs(), seed=17)
    assert other["split_book"] != man["split_book"]
    # nested cap: done via held-out check
    assert man["disjoint"] is True and man["locked_eval_used_for_tuning"] is False
    assert man["locked_eval"]["held_out_libri_pair_count"] == len(held)


def test_split_validation_rejects_overlap_duplicates_stratification_and_leaks():
    man, held, _ = manifest_and_held()
    good_splits = copy.deepcopy(man["splits"])
    good_book = copy.deepcopy(man["split_book"])
    s3.validate_split_sets(good_splits, good_book, held)

    bad = copy.deepcopy(good_splits)
    bad["dev_screen"][0] = bad["calib_train"][0]
    with pytest.raises(s3.SplitDisciplineError, match="overlap|duplicate"):
        s3.validate_split_sets(bad, good_book, held)

    dup = copy.deepcopy(good_splits)
    dup["dev_screen"][-1] = dup["dev_screen"][0]
    with pytest.raises(s3.SplitDisciplineError):
        s3.validate_split_sets(dup, good_book, held)

    bad_strat = copy.deepcopy(good_splits)
    bad_strat["dev_screen"][0] = ["test-other", 9999]
    with pytest.raises(s3.SplitDisciplineError, match="20 test-clean"):
        s3.validate_split_sets(bad_strat, good_book, held)

    leak = copy.deepcopy(good_splits)
    leak_pair = list(next(p for p in held if p[0] == "test-clean"))
    leak["dev_screen"][0] = leak_pair
    with pytest.raises(s3.SplitDisciplineError, match="intersects"):
        s3.validate_split_sets(leak, good_book, held)

    not_nested = copy.deepcopy(good_splits)
    not_nested["calib_train"] = list(reversed(not_nested["calib_train"]))
    with pytest.raises(s3.SplitDisciplineError, match="first 20"):
        s3.validate_split_sets(not_nested, good_book, held)

    low_pool = [i for i in range(100)]
    with pytest.raises(s3.SplitDisciplineError, match="insufficient"):
        s3.draw_split_indices(low_pool, list(range(1000, 1200)), set())


def test_split_manifest_reuse_and_tamper_refusal(tmp_path):
    inputs = synthetic_inputs()
    path = tmp_path / "splits.json"
    first = s3.build_or_load_split_manifest(path, inputs, seed=s3.DEFAULT_SPLIT_SEED)
    assert path.exists() and first["loaded_from"] == str(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    # reload with a different seed still reuses the validated saved manifest
    second = s3.build_or_load_split_manifest(path, inputs, seed=999)
    assert second["split_book"] == saved["split_book"]
    # tampered overlap is refused, never silently overwritten
    tampered = copy.deepcopy(saved)
    tampered["splits"]["dev_screen"][0] = tampered["splits"]["calib_train"][0]
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(s3.SplitDisciplineError):
        s3.build_or_load_split_manifest(path, inputs)


def test_locked_eval_manifest_resolution_and_u24_paced22_composition():
    inputs = synthetic_inputs()
    locked = s3.resolve_locked_eval(inputs["libri_meta"], inputs["long_meta"], inputs["canary_keys"])
    assert locked["libri90"]["n"] == 14 and locked["long27"]["n"] == 4
    assert locked["tv"]["keys"] == ["tv"]
    assert locked["canaries"]["n"] == 7
    assert locked["u24_paced22"]["n"] == 7 + 10
    assert locked["u24_paced22"]["keys"][:7] == inputs["canary_keys"]
    assert locked["u24_paced22"]["keys"][7:] == locked["libri90"]["keys"][:10]
    pairs = {tuple(p) for p in locked["held_out_libri_pairs"]}
    assert ("test-clean", 0) in pairs and ("test-clean", 258) in pairs
    assert ("test-clean", 319) in pairs and ("test-other", 354) in pairs
    assert ("test-other", 2702) in pairs


# ---------------------------------------------------------------------------
# scoring contract: OASR primary, raw HF secondary, legacy proxy separate
# ---------------------------------------------------------------------------
def test_oasr_primary_raw_hf_secondary_and_legacy_are_separate_metrics():
    ref, hyp = "Hello, world!", "hello world"
    got = s3.score_ref_hyp(ref, hyp, fake_wn)
    # OASR normalizes case/punctuation -> zero edits here
    assert got["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
    assert got["oasr_wer"]["scorer"] == "hf_open_asr_leaderboard"
    assert got["oasr_wer"]["edits"] == 0 and got["oasr_wer_percent"] == 0.0
    assert got["oasr_wer"]["implementation"] == s3.PRIMARY_SCORER_IMPLEMENTATION
    assert got["oasr_wer"]["normalizer_revision"] == eval_contract.OASR_NORMALIZER_REVISION
    # raw HF preserves case + punctuation -> both words differ
    assert got["raw_hf_wer"]["scorer"] == "hf_wer"
    assert got["raw_hf_wer"]["S"] == 2 and got["raw_hf_wer_percent"] == pytest.approx(100.0)
    assert "NOT primary OASR" in got["raw_hf_wer_note"]
    # legacy Whisper-proxy is labelled separately and never OASR/raw HF
    leg = got["legacy_whisper_proxy"]
    assert leg["scorer"] == "whisper_proxy"
    assert "NOT OASR" in leg["note"] and "NOT raw HF" in leg["note"]
    assert leg["wer"]["edits"] == 0 and leg["wer_percent"] == 0.0
    assert got["oasr_wer_percent"] == 0.0 and got["legacy_whisper_proxy_wer_percent"] == 0.0
    assert s3.PRIMARY_SCORER == "hf_open_asr_leaderboard"
    assert s3.eval_contract.SCORER_NAME == "hf_wer"  # raw HF is a distinct scorer name


def test_legacy_proxy_fails_loudly_without_normalizer():
    with pytest.raises(RuntimeError, match="Whisper EnglishTextNormalizer unavailable"):
        s3.legacy_proxy_from_scores("a b", "a b", None)


def test_pooled_legacy_proxy_counts_penalty_and_label():
    rows = [{"legacy_whisper_proxy": {"normalizer": "EnglishTextNormalizer",
                                       "wer": {"edits": 1, "words": 10, "penalty": 0, "wer": 0.1}}},
            {"legacy_whisper_proxy": {"normalizer": "EnglishTextNormalizer",
                                       "wer": {"edits": 2, "words": 10, "penalty": 0, "wer": 0.2}}}]
    pooled = s3.pooled_legacy_proxy(rows)
    assert pooled["wer_percent"] == pytest.approx(15.0)
    assert pooled["scorer"] == "whisper_proxy"
    assert "NOT OASR" in pooled["note"]


# ---------------------------------------------------------------------------
# pure metrics helpers
# ---------------------------------------------------------------------------
def test_emitting_frame_recall_matches_step4_definition_and_pools():
    trace = [{"frame": 2, "token": 8}, {"frame": 2, "token": 5}, {"frame": 8, "token": 3}]
    teacher_frames = np.asarray([2, 4, 6])
    teacher_tokens = np.asarray([8, 5, 3])
    got = s3.emitting_frame_recall(trace, teacher_frames, teacher_tokens)
    assert got["teacher_emitting_frames"] == 3
    assert got["hyp_emitting_frames"] == 3
    assert got["matched_frames"] == 2          # both hyp emissions at frame 2 land in teacher set
    assert got["recall"] == pytest.approx(2.0 / 3.0)
    assert got["matched_frame_tokens"] == 1
    assert got["token_recall"] == pytest.approx(1.0 / 3.0)
    assert s3.emitting_frame_recall([], np.asarray([]))["recall"] is None
    pooled = s3.pool_emitting([{"emitting_frame": got}, {"emitting_frame": {
        "teacher_emitting_frames": 1, "hyp_emitting_frames": 1, "matched_frames": 1,
        "matched_frame_tokens": 1}}])
    assert pooled["teacher_emitting_frames"] == 4 and pooled["matched_frames"] == 3
    assert pooled["emitting_frame_recall"] == pytest.approx(0.75)
    assert pooled["emitting_frame_token_recall"] == pytest.approx(0.5)


def _logits(token_id, skip):
    v = np.full(se.VOCAB + se.N_DUR, -5.0, dtype=np.float32)
    v[token_id] = 5.0
    v[se.VOCAB + skip] = 5.0
    return v


def test_join_stats_recorder_is_read_only_and_counts_blanks_and_durations():
    outputs = [_logits(se.BLANK_ID, 1), _logits(7, 0), _logits(se.BLANK_ID, 2),
               _logits(9, 4), _logits(se.BLANK_ID, 0)]
    calls = []

    class FakeItdt:
        def __init__(self):
            self._join = self._orig_join

        def _orig_join(self, enc, dec):
            out = outputs[len(calls)]
            calls.append((enc, dec, out))
            return out

    itdt = FakeItdt()
    rec = s3.JoinStatsRecorder()
    rec_join = rec.wrap_join(itdt._join)
    itdt._join = rec_join
    for enc, dec in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]:
        got = itdt._join(enc, dec)
        assert got is calls[-1][2]  # exact logits object returned unchanged
    assert rec.n_joins == 5 and rec.n_blank == 3
    assert rec.blank_rate == pytest.approx(0.6)
    assert rec.duration_hist == [2, 1, 1, 0, 1]
    assert rec.duration_hist_normalized()[0] == pytest.approx(0.4)
    assert sum(rec.duration_hist) == rec.n_joins


def test_numeric_stats_linear_type7_and_empty():
    xs = [60.0, 62.0, 64.0, 66.0, 68.0, 70.0, 72.0, 74.0, 76.0, 78.0]
    st = s3.numeric_stats(xs, digits=4)
    assert st["n"] == 10 and st["p50"] == pytest.approx(69.0)
    assert st["p95"] == pytest.approx(77.1)
    assert st["mean"] == pytest.approx(69.0) and st["min"] == 60.0 and st["max"] == 78.0
    assert s3.numeric_stats([]) == {"n": 0, "mean": None, "p50": None, "p95": None,
                                    "min": None, "max": None}
    with pytest.raises(ValueError):
        s3.linear_percentile(xs, 1.2)


# ---------------------------------------------------------------------------
# preflight: ORT 1.22.0, threads 2, >=2 GiB disk, HeavyLock, one session
# ---------------------------------------------------------------------------
def test_ort_and_threads_assertions():
    assert s3.require_ort_122("1.22.0") == "1.22.0"
    for bad in ("1.22.1", "1.21.0", "1.27.0", None, "unknown"):
        with pytest.raises(s3.OrtVersionError):
            s3.require_ort_122(bad)
    assert s3.require_threads_2(2) == 2
    for bad in (1, 4, 0, -2):
        with pytest.raises(s3.ThreadsAssertionError):
            s3.require_threads_2(bad)


def test_disk_preflight_hard_2gb_floor(tmp_path):
    ok = s3.disk_space_preflight(
        tmp_path / "new" / "out.json", usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES))
    assert ok["ok"] and ok["required_free_bytes"] == 2 * 1024 ** 3
    with pytest.raises(s3.DiskPreflightError):
        s3.disk_space_preflight(tmp_path, usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES - 1))
    with pytest.raises(ValueError):
        s3.disk_space_preflight(
            tmp_path, min_free_bytes=s3.MIN_FREE_BYTES - 1,
            usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES))


def test_preflight_ort_phase_requires_lock_version_threads_and_disk(tmp_path):
    paths = s3.RunPaths(tmp_path / "out.json", tmp_path / "split.json", tmp_path / "ckpt",
                        tmp_path / "cache", tmp_path / "model")
    paths.cache_root.mkdir()

    def free_min(_p):
        return SimpleNamespace(free=s3.MIN_FREE_BYTES)

    with pytest.raises(s3.Step3Error, match="HeavyEvalLock"):
        s3.preflight_ort_phase("timing", threads=2, disk_paths=[paths.cache_root],
                               ort_version_getter=lambda: "1.22.0",
                               heavy_lock_held=False, usage=free_min)
    with pytest.raises(s3.OrtVersionError):
        s3.preflight_ort_phase("timing", threads=2, disk_paths=[paths.cache_root],
                               ort_version_getter=lambda: "1.22.1",
                               heavy_lock_held=True, usage=free_min)
    with pytest.raises(s3.ThreadsAssertionError):
        s3.preflight_ort_phase("timing", threads=4, disk_paths=[paths.cache_root],
                               ort_version_getter=lambda: "1.22.0",
                               heavy_lock_held=True, usage=free_min)
    with pytest.raises(s3.DiskPreflightError):
        s3.preflight_ort_phase("timing", threads=2, disk_paths=[paths.cache_root],
                               ort_version_getter=lambda: "1.22.0",
                               heavy_lock_held=True,
                               usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES - 5))
    ev = s3.preflight_ort_phase("timing", threads=2, disk_paths=[paths.cache_root, paths.ckpt_dir],
                                ort_version_getter=lambda: "1.22.0", heavy_lock_held=True,
                                lock_wait_s=1.25, usage=free_min)
    assert ev["ort_version"] == "1.22.0" and ev["ort_version_asserted"] is True
    assert ev["threads"] == 2 and ev["threads_asserted"] is True
    assert ev["heavy_lock_held"] is True and ev["lock_wait_s"] == 1.25
    assert ev["disk_ok"] is True and ev["one_encoder_session_asserted"] is True
    assert all(r["ok"] and r["required_free_bytes"] == 2 * 1024 ** 3 for r in ev["disk_preflight"])


def test_one_encoder_session_guard_refuses_concurrent_sessions():
    guard = s3.EncoderSessionGuard()
    with guard.acquire("timing"):
        assert guard.active == 1
        with pytest.raises(s3.Step3Error, match="one encoder session"):
            with guard.acquire("baseline_q5"):
                pass
    with guard.acquire("baseline_q5"):
        pass
    st = guard.stats()
    assert st["max_concurrent_encoder_sessions"] == 1
    assert st["total_encoder_sessions_acquired"] == 2
    assert st["active_encoder_sessions"] == 0 and st["one_encoder_session_asserted"] is True


# ---------------------------------------------------------------------------
# quiet window + timing curve
# ---------------------------------------------------------------------------
class FakeClockCounter:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)


def test_await_quiet_window_success_timeout_and_unavailable():
    clk = FakeClockCounter()
    seq = [80.0, 40.0, 10.0, 12.0]

    def cpu_fn(iv):
        clk.advance(iv)
        return seq.pop(0)

    out = s3.await_quiet_window(cpu_fn, threshold=25.0, interval_s=0.5, consecutive=2,
                                max_wait_s=10.0, now_fn=clk.now)
    assert out["available"] is True and out["ok"] is True
    assert out["samples"] == [80.0, 40.0, 10.0, 12.0]
    assert out["waited_s"] == pytest.approx(2.0)

    clk2 = FakeClockCounter()

    def busy(iv):
        clk2.advance(iv)
        return 99.0

    out2 = s3.await_quiet_window(busy, threshold=25.0, interval_s=0.5, consecutive=2,
                                 max_wait_s=2.0, now_fn=clk2.now)
    assert out2["available"] is True and out2["ok"] is False
    assert "CPU stayed above 25.0%" in out2["reason"]
    with mock.patch.object(s3, "default_cpu_sampler", return_value=None):
        unavail = s3.check_quiet_window()
    assert unavail["available"] is False and unavail["ok"] is None


def test_timing_specs_and_build_timing_mel_geometry():
    specs = s3.timing_specs()
    assert [x["E"] for x in specs] == [5, 6, 7, 8, 9, 10, 12, 14]
    assert all(x["session_core_q"] == 5 and x["lookahead_for_E"] == x["E"] - 5 for x in specs)
    assert all(x["T_total"] == 128 + x["E"] and x["core"] == 5 for x in specs)
    raw = np.random.default_rng(0).standard_normal((se.N_MELS, 300)).astype(np.float32)
    mel = s3.build_timing_mel(raw, min_frames=2400)
    assert mel.shape[0] == se.N_MELS and mel.shape[1] >= 2400
    assert np.isfinite(mel).all()


class _FakeChunk:
    def __init__(self, T_new, core, cache_len_before, enc_s):
        self.T_new = int(T_new)
        self.core = int(core)
        self.cache_len_before = int(cache_len_before)
        self.T_total = int(cache_len_before) + int(T_new)
        self.enc_s = float(enc_s)


class _FakeTimingEncoder:
    def __init__(self, *, Q=5, steady=False, steady_after=0, wrong_E=False, enc_s=0.01):
        self.core_q = Q
        self.lookahead = 0
        self.conv_halo = "none"
        self.linpos_prefix_s = 0.0
        self.steady = steady
        self.steady_after = steady_after
        self.wrong_E = wrong_E
        self.enc_s = enc_s
        self.calls = 0
        self._mel = None
        self._mel_start = 0
        self.n_mel = 0

    def reset(self):
        self.calls = 0

    def set_chunk_halo_policy(self, fn):
        self.policy = fn

    def _run_chunk(self, T_expected=None):
        E = self.core_q + int(self.lookahead)
        if self.steady or self.calls >= self.steady_after:
            before = 128
        else:
            before = max(0, self.calls * self.core_q)
        self.calls += 1
        return _FakeChunk(E + (1 if self.wrong_E else 0), self.core_q, before, self.enc_s)


def _perf_from_intervals_ms(intervals_ms):
    # perf_counter is called twice per measured chunk: start (previous end) then end.
    ts = [0.0]
    for ms in intervals_ms:
        ts.append(ts[-1] + ms / 1000.0)
        ts.append(ts[-1])
    it = iter(ts)
    return lambda: next(it)


def test_measure_timing_curve_three_warmups_ten_reps_honest_stats():
    reps_ms = [60.0, 62.0, 64.0, 66.0, 68.0, 70.0, 72.0, 74.0, 76.0, 78.0]
    # steady from the first chunk for this fake; E=7 then E=9 (Q=5 -> lookahead 2, 4)
    intervals = ([100.0, 100.0, 100.0] + reps_ms) * 2
    enc = _FakeTimingEncoder(Q=5, steady=True)
    quiet_calls = []

    def quiet_fn():
        quiet_calls.append(1)
        return {"available": True, "ok": True}

    mel = np.zeros((se.N_MELS, 2400), dtype=np.float32)
    rows = s3.measure_timing_curve(
        enc, mel, e_values=[7, 9], perf_counter=_perf_from_intervals_ms(intervals),
        rss_fn=lambda: 1000.0, peak_fn=lambda: 1200.0, quiet_fn=quiet_fn)
    assert [r["E"] for r in rows] == [7, 9]
    assert len(quiet_calls) == 2
    for r in rows:
        assert r["warmups"] == 3 and r["reps"] == 10
        assert r["warmup_ms"] == [100.0, 100.0, 100.0]
        assert r["reps_ms"] == reps_ms
        assert r["n"] == 10
        assert r["p50_ms"] == pytest.approx(69.0) and r["p95_ms"] == pytest.approx(77.1)
        assert r["min_ms"] == 60.0 and r["max_ms"] == 78.0
        assert r["steady_rss_mb"] == 1000.0 and r["peak_rss_mb"] == 1200.0
        assert r["T_total"] == 128 + r["E"] and r["session_core_q"] == 5
        assert r["lookahead_for_E"] == r["E"] - 5
        assert r["paced"] is False and r["alignment_clock"] is None
        assert r["gate_eligible"] is False and r["latency"] is None
        assert r["latency_reason"] == s3.TIMING_LATENCY_REASON
        assert r["linpos_prefix_ms_during_reps"] == 0.0


def test_measure_timing_curve_skips_nonsteady_chunks_and_uses_one_persistent_encoder():
    reps_ms = [50.0 + i for i in range(10)]
    # 4 non-steady chunks (cache_len_before <128), then 3 warmups + 10 reps steady
    intervals = [30.0] * 4 + [70.0] * 3 + reps_ms
    enc = _FakeTimingEncoder(Q=5, steady=False, steady_after=4)
    mel = np.zeros((se.N_MELS, 2400), dtype=np.float32)
    rows = s3.measure_timing_curve(enc, mel, e_values=[8], perf_counter=_perf_from_intervals_ms(intervals),
                                   rss_fn=lambda: 900.0, peak_fn=lambda: 1100.0)
    r = rows[0]
    assert r["chunks_to_steady"] == 5  # 4 non-steady + first steady chunk (1-based)
    assert r["warmup_ms"] == [70.0, 70.0, 70.0]
    assert r["reps_ms"] == reps_ms
    assert r["p50_ms"] == pytest.approx(54.5)
    assert enc.calls == 4 + 3 + 10  # all chunks on the same encoder object/session
    assert enc.lookahead == 3 and enc.conv_halo == "mean"


def test_measure_timing_curve_rejects_wrong_E_or_Q():
    enc = _FakeTimingEncoder(Q=5, steady=True, wrong_E=True)
    mel = np.zeros((se.N_MELS, 2400), dtype=np.float32)
    with pytest.raises(RuntimeError, match="E mismatch"):
        s3.measure_timing_curve(enc, mel, e_values=[7],
                                perf_counter=_perf_from_intervals_ms([50.0] * 26))
    with pytest.raises(ValueError, match="core_q"):
        s3.measure_timing_curve(_FakeTimingEncoder(Q=6), mel, e_values=[7],
                                perf_counter=_perf_from_intervals_ms([50.0] * 26))
    with pytest.raises(ValueError, match="< session Q"):
        s3.measure_timing_curve(_FakeTimingEncoder(Q=5), mel, e_values=[4],
                                perf_counter=_perf_from_intervals_ms([50.0] * 26))


def _make_timing_rows(p50_by_e=None, reps_by_e=None):
    p50_by_e = p50_by_e or {}
    reps_by_e = reps_by_e or {}
    rows = []
    for E in s3.TIMING_E:
        p50 = p50_by_e.get(E, 50.0 + 3.0 * E)
        reps = reps_by_e.get(E, [round(p50 - 0.45 + 0.1 * i, 4) for i in range(10)])
        st = s3.numeric_stats(reps, digits=4)
        rows.append({
            "row_id": f"timing:E{E}", "phase": "timing", "E": E, "session_core_q": 5,
            "lookahead_for_E": E - 5, "core": 5, "W": 128, "T_total": 128 + E, "past_len": 128,
            "halo": "mean", "warmups": 3, "reps": 10, "warmup_ms": [70.0, 70.0, 70.0],
            "reps_ms": reps, "enc_s_ms": reps, "n": 10, "mean_ms": st["mean"],
            "p50_ms": st["p50"], "p95_ms": st["p95"], "min_ms": st["min"], "max_ms": st["max"],
            "steady_rss_mb": 1000.0, "peak_rss_mb": 1200.0,
            "linpos_prefix_ms_during_reps": 0.0,
            "quiet_window": {"available": True, "ok": True, "threshold_percent": 25.0},
            "measurement": "MEASURED", "paced": False, "alignment_clock": None,
            "gate_eligible": False, "stream_time_measured": False, "latency": None,
            "latency_reason": s3.TIMING_LATENCY_REASON,
        })
    return rows


def test_timing_summary_is_measured_and_ols_fit_is_explicitly_derived():
    rows = _make_timing_rows()
    summ = s3.summarize_timing_rows(rows)
    assert summ["complete"] is True and summ["measurement"] == "MEASURED"
    assert summ["by_E_ms"]["7"]["p50"] == pytest.approx(71.0)
    fit = summ["derived_ols_fit"]
    assert fit["label"] == "DERIVED_NOT_MEASUREMENT"
    assert fit["used_for_verdicts"] is False and fit["extrapolated_points"] is None
    assert "NEVER used for verdicts" in fit["note"]
    assert fit["slope_ms_per_E"] == pytest.approx(3.0) and fit["intercept_ms"] == pytest.approx(50.0)
    assert summ["paced"] is False and summ["alignment_clock"] is None
    assert summ["latency"] is None and summ["latency_reason"] == s3.TIMING_LATENCY_REASON
    incomplete = s3.summarize_timing_rows(rows[:4])
    assert incomplete["complete"] is False
    assert incomplete["by_E_ms"]["14"]["p50"] is None and incomplete["by_E_ms"]["14"]["n"] == 0


# ---------------------------------------------------------------------------
# RTS timing-fit verdict (measured T(7), T(9) only; separate from selection)
# ---------------------------------------------------------------------------
def _configs_for_overhead(*, paced_overhead=None):
    out = {}
    for name in s3.CONFIG_ORDER:
        cfg = s3.CONFIGS[name]
        is_cand = cfg.role == "candidate"
        enc_rtf = 0.16
        compute = (enc_rtf + (paced_overhead if paced_overhead is not None else 0.02)) if is_cand else 0.19
        out[name] = {"name": name, "role": cfg.role, "paced": is_cand,
                     "enc_rtf": enc_rtf if is_cand else 0.15,
                     "compute_rtf": compute if is_cand else 0.19,
                     "oasr_wer_percent": 5.0, "blank_rate": 0.6}
    return out


def test_rts_timing_verdict_uses_measured_rows_and_reports_rtf_and_lag_separately():
    rows = _make_timing_rows(p50_by_e={7: 70.0, 9: 75.0})
    summ = s3.summarize_timing_rows(rows)
    v = s3.evaluate_rts_timing(summ, _configs_for_overhead(paced_overhead=0.012))
    assert v["overhead_rtf"] == pytest.approx(0.012)
    assert v["overhead_rtf_source"] == "MEASURED_MEDIAN_PACED_BASELINE_COMPUTE_MINUS_ENC_RTF"
    q5 = v["q5_e7"]
    assert q5["measured_T_ms_p50"] == 70.0
    assert q5["encoder_rtf_p50"] == pytest.approx(70.0 / 400.0)
    assert q5["projected_compute_rtf_p50"] == pytest.approx(70.0 / 400.0 + 0.012)
    assert q5["rtf_fit"] == "FIT" and q5["lag_fit"] == "FIT" and q5["verdict"] == "FIT"
    assert q5["lag_lower_bound_s_p50"] == pytest.approx(0.4 + 0.07 + 0.012 * 0.4)
    assert q5["T_ms_p50_le_plan_kill_threshold"] is True
    q6 = v["q6_e9"]
    assert q6["measured_T_ms_p50"] == 75.0
    assert q6["rtf_fit"] == "FIT" and q6["lag_fit"] == "FAIL"
    assert q6["verdict"] == "RTF_FIT_LAG_FAIL"
    assert q6["lag_lower_bound_s_p50"] == pytest.approx(0.48 + 0.075 + 0.012 * 0.48)
    assert v["overall_verdict"] == "Q5_E7_FIT_Q6_E9_NOT_FIT"
    assert v["paced"] is False and v["alignment_clock"] == "model_clock"
    assert v["gate_eligible"] is False and v["latency"] is None
    assert "separately from small-Q/A" in v["label"]


def test_rts_verdict_both_fit_and_kill_thresholds():
    v = s3.evaluate_rts_timing(s3.summarize_timing_rows(_make_timing_rows({7: 70.0, 9: 64.0})),
                               _configs_for_overhead(paced_overhead=0.012))
    assert v["q6_e9"]["lag_lower_bound_s_p50"] == pytest.approx(0.48 + 0.064 + 0.012 * 0.48)
    assert v["q6_e9"]["verdict"] == "FIT"
    assert v["overall_verdict"] == "BOTH_Q5_E7_AND_Q6_E9_FIT"

    v2 = s3.evaluate_rts_timing(s3.summarize_timing_rows(_make_timing_rows({7: 85.0, 9: 64.0})),
                                _configs_for_overhead(paced_overhead=0.012))
    assert v2["q5_e7"]["rtf_fit"] == "FAIL" and v2["q5_e7"]["verdict"] == "FAIL"
    assert v2["q5_e7"]["T_ms_p50_le_plan_kill_threshold"] is False  # 85 > 76 ms
    assert v2["q6_e9"]["rtf_fit"] == "FIT" and v2["q6_e9"]["verdict"] == "FIT"
    assert v2["overall_verdict"] == "Q6_E9_FIT_Q5_E7_NOT_FIT"


def test_rts_verdict_never_uses_extrapolated_fit_and_fallback_overhead_is_labeled():
    rows = [r for r in _make_timing_rows({7: 70.0, 9: 75.0}) if r["E"] != 7]
    summ = s3.summarize_timing_rows(rows)
    assert summ["derived_ols_fit"] is not None  # OLS exists from remaining Es ...
    v = s3.evaluate_rts_timing(summ, _configs_for_overhead())
    assert v["q5_e7"]["verdict"] == "UNMEASURED"     # ... but is never used to fill E=7
    assert v["q5_e7"]["measured_T_ms_p50"] is None
    assert "extrapolated fit is forbidden" in v["q5_e7"]["reasons"][0]
    assert v["q6_e9"]["verdict"] == "RTF_FIT_LAG_FAIL"

    no_paced = {n: {"paced": False, "enc_rtf": None, "compute_rtf": None} for n in s3.CONFIG_ORDER}
    v2 = s3.evaluate_rts_timing(s3.summarize_timing_rows(_make_timing_rows({7: 70.0, 9: 64.0})), no_paced)
    assert v2["overhead_rtf"] == pytest.approx(s3.PLAN_OVERHEAD_RTF_FALLBACK)
    assert v2["overhead_rtf_source"] == "PLAN_DERIVED_0.0121_FALLBACK_NOT_MEASURED"


# ---------------------------------------------------------------------------
# synthetic baseline rows + summaries + selection
# ---------------------------------------------------------------------------
def make_row(pair, cfg_name, *, index=0, ref=None, hyp=None, paced=False, lag=0.45,
             lag_jitter=0.0, compute_rtf=0.18, audio_s=5.0, n_joins=100, n_blank=60,
             duration_hist=None, empty=False, loop=False,
             teacher_frames=None, trace_frames=None, teacher_tokens=None, trace_tokens=None):
    split, idx = pair
    cfg = s3.CONFIGS[cfg_name]
    ref = ref if ref is not None else (
        f"reference sentence number {index} alpha beta gamma delta epsilon zeta eta theta")
    hyp = ref if hyp is None else hyp
    if empty:
        hyp = ""
    if loop:
        hyp = " ".join(["loop one two three"] * 12)
    trace_frames = trace_frames or [0, 2, 4]
    trace_tokens = trace_tokens or [10, 11, 12]
    trace = [{"index": i, "frame": f, "token": t, "piece": "▁tok", "t_s": (f + 1) * se.FRAME_S}
             for i, (f, t) in enumerate(zip(trace_frames, trace_tokens))]
    teacher_frames = teacher_frames or [0, 2, 4, 6, 8]
    teacher_tokens = teacher_tokens or [10, 11, 12, 13, 14]
    t_scores = s3.score_ref_hyp(ref, ref, fake_wn)
    teacher = {"text": ref, "ref": ref, "emitting_frames": teacher_frames,
               "emitting_tokens": teacher_tokens, "token_ids": teacher_tokens,
               "n_joins": len(teacher_frames), "n_tokens": len(teacher_frames),
               "n_encoder_frames": 10, "teacher_kind": "synthetic",
               "oasr_wer": t_scores["oasr_wer"], "oasr_wer_percent": t_scores["oasr_wer_percent"],
               "raw_hf_wer": t_scores["raw_hf_wer"],
               "raw_hf_wer_percent": t_scores["raw_hf_wer_percent"],
               "legacy_whisper_proxy": t_scores["legacy_whisper_proxy"]}
    raw = np.zeros((se.N_MELS, int(round(audio_s / s3.MEL_FRAME_S))), dtype=np.float32)
    rec = s3.JoinStatsRecorder()
    rec.n_joins = int(n_joins)
    rec.n_blank = int(n_blank)
    hist = list(duration_hist or [10, 50, 30, 8, 2])
    assert sum(hist) == n_joins
    rec.duration_hist = hist
    mc = s3.e2e.MetricChunk(chunk=0, core=cfg.core_q, pos_core=0, tokens=trace, raw_mel_max=-5.0)
    item = {"key": f"{split}:{idx}", "set": split, "idx": idx,
            "group": "clean" if split == "test-clean" else "other", "ref": ref, "dur_s": audio_s}
    row = s3._common_row_fields(item, cfg, raw, hyp, trace, rec, teacher, fake_wn, [mc])
    row.update({"row_id": f"dev_screen:{split}:{idx}:{cfg_name}", "paced": bool(paced),
                "stream_time_measured": bool(paced)})
    a = float(row["audio_s"])
    overhead_rtf = 0.012
    enc_rtf = compute_rtf - overhead_rtf
    row.update({
        "enc_s": enc_rtf * a, "dec_s": overhead_rtf * a,
        "compute_s": compute_rtf * a, "enc_rtf": enc_rtf,
        "dec_rtf": overhead_rtf, "compute_rtf": compute_rtf,
        "chunk_ms_list": [50.0, 60.0],
        "chunk_ms_stats": {"mean": 55.0, "p50": 55.0, "p95": 59.5, "max": 60.0, "n": 2},
        "n_full_lookahead_chunks": 20, "n_chunks": 20,
    })
    if paced:
        lags = [round(lag + lag_jitter * ((i % 5) - 2), 6) for i in range(20)]
        tstats = s3.numeric_stats(lags, digits=6)
        row.update({
            "alignment_clock": "model_clock", "gate_eligible": False,
            "latency": {"paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
                        "wall_lag_p50_s": tstats["p50"], "wall_lag_p95_s": tstats["p95"],
                        "ttft_s": 0.5, "late_feed_count": 0, "max_feed_lateness_s": 0.0,
                        "token_lags_s": lags, "n_tokens": len(lags)},
            "latency_reason": None, "wall_s": a, "e2e_rtf": 1.0, "e2e_paced_rtf": 1.0,
        })
    else:
        row.update({
            "alignment_clock": None, "gate_eligible": False, "latency": None,
            "latency_reason": s3._latency_reason_for(cfg, False),
            "e2e_paced_rtf": None, "e2e_rtf": None,
        })
    return row


def make_rows(pairs, cfg_name, *, paced=False, hyp_fn=None, **kwargs):
    rows = []
    for i, pair in enumerate(pairs):
        kw = dict(kwargs)
        if hyp_fn is not None:
            kw["hyp"] = hyp_fn(i)
        rows.append(make_row(pair, cfg_name, index=i, paced=paced, **kw))
    return rows


def test_summarize_paced_config_primary_oasr_pooled_and_all_metrics(manifest):
    pairs = dev_pairs(manifest)

    def hyp_fn(i):
        base = f"reference sentence number {i} alpha beta gamma delta epsilon zeta eta theta"
        if i % 3 == 0:
            return base.replace("alpha", "omega")  # substitution in every metric
        if i % 5 == 0:
            return base.upper()                    # OASR normalizes case; raw HF counts it
        return base

    rows = make_rows(pairs, "q5a3", paced=True, hyp_fn=hyp_fn, lag=0.45, lag_jitter=0.004,
                     compute_rtf=0.18, n_joins=100, n_blank=60)
    # vary blank/joins on one row to verify pooling is micro, not mean-of-means
    rows[0]["n_joins"], rows[0]["n_blank_joins"] = 50, 40
    rows[0]["blank_rate"] = 40 / 50
    rows[0]["duration_hist"] = [5, 20, 15, 8, 2]
    summ = s3.summarize_baseline_config(
        s3.CONFIGS["q5a3"], rows, paced=True, encoder_cache_dir="cache/q5",
        expected_keys=[f"{a}:{b}" for a, b in pairs])
    refs = [r["ref"] for r in sorted(rows, key=lambda r: r["key"])]
    hyps = [r["hypothesis"] for r in sorted(rows, key=lambda r: r["key"])]
    direct_oasr = eval_contract.oasr_wer(refs, hyps)
    direct_hf = eval_contract.hf_wer(refs, hyps)
    assert summ["primary_scorer"] == "hf_open_asr_leaderboard"
    assert summ["scorer"] == "hf_open_asr_leaderboard"
    assert summ["oasr_wer"]["align_manifests_crosscheck"]["match"] is True
    assert summ["oasr_wer_percent"] == pytest.approx(direct_oasr["pooled_wer_percent"])
    assert summ["dev_screen_wer_percent"] == pytest.approx(direct_oasr["pooled_wer_percent"])
    assert summ["raw_hf_wer_percent"] == pytest.approx(direct_hf["pooled_wer_percent"])
    assert summ["raw_hf_wer_percent"] != summ["oasr_wer_percent"]  # raw HF is a distinct metric
    assert "NOT primary OASR" in summ["raw_hf_wer_note"]
    leg = summ["legacy_whisper_proxy"]
    assert leg["scorer"] == "whisper_proxy" and "NOT OASR" in leg["note"]
    assert summ["legacy_whisper_proxy_wer_percent"] == leg["wer_percent"]
    assert summ["complete_30"] is True and summ["n_clips"] == 30
    # blank_rate = pooled micro; duration hist sums to joins
    total_joins = sum(r["n_joins"] for r in rows)
    total_blank = sum(r["n_blank_joins"] for r in rows)
    assert summ["blank_rate"] == pytest.approx(total_blank / total_joins)
    assert sum(summ["duration_hist"]) == total_joins
    assert len(summ["duration_hist_normalized"]) == 5
    assert 0.0 <= summ["blank_rate"] <= 1.0
    assert summ["empty_count"] == 0 and summ["loop_4gram_count"] == 0
    # emitting-frame recall pooled (3 matched frames / 5 teacher frames per clip)
    assert summ["emitting_frame_recall"] == pytest.approx(3.0 / 5.0)
    assert summ["emitting_frame_token_recall"] == pytest.approx(3.0 / 5.0)
    # compute rtf from summed work / summed audio
    audio_s = sum(r["audio_s"] for r in rows)
    assert summ["compute_rtf"] == pytest.approx(sum(r["compute_s"] for r in rows) / audio_s)
    assert summ["enc_rtf"] == pytest.approx(sum(r["enc_s"] for r in rows) / audio_s)
    assert summ["e2e_paced_rtf"] == pytest.approx(1.0)
    # paced model-clock latency: pooled p50/p95 from all token lags
    all_lags = [x for r in rows for x in r["latency"]["token_lags_s"]]
    st = s3.numeric_stats(all_lags, digits=6)
    assert summ["paced"] is True and summ["paced_measured"] is True
    assert summ["alignment_clock"] == "model_clock"
    assert summ["gate_eligible"] is False and "model_clock" in summ["gate_eligible_reason"]
    assert summ["stream_time_measured"] is True
    assert summ["latency"]["wall_lag_p50_s"] == pytest.approx(st["p50"])
    assert summ["wall_lag_p95_s"] == pytest.approx(st["p95"])
    assert summ["latency_reason"] is None
    assert summ["feasible_for_selection"] is True and summ["feasibility_reasons"] == []
    assert summ["checks"]["compute_rtf_le_0.20"] and summ["checks"]["wall_lag_p50_le_0.56"]
    # compact rows carry no parseable geometry keys (prevents Step-4 same-geometry ambiguity)
    for r in summ["rows"]:
        assert "geometry" not in r and "core_q" not in r and "lookahead" not in r
        assert r["paced"] is True and r["alignment_clock"] == "model_clock"
        assert r["gate_eligible"] is False


def test_summarize_unpaced_diagnostics_and_control_have_null_latency_and_reason(manifest):
    pairs = dev_pairs(manifest)
    for name, reason_frag in (("q6a4", "diagnostic-only geometry"), ("u24_control", "U24 control")):
        rows = make_rows(pairs, name, paced=False, compute_rtf=0.19)
        summ = s3.summarize_baseline_config(
            s3.CONFIGS[name], rows, paced=False, encoder_cache_dir=f"cache/q{s3.CONFIGS[name].core_q}",
            expected_keys=[f"{a}:{b}" for a, b in pairs])
        assert summ["complete_30"] is True and summ["status"] == "MEASURED"
        assert summ["paced"] is False and summ["paced_measured"] is False
        assert summ["latency"] is None
        assert summ["wall_lag_p50_s"] is None and summ["wall_lag_p95_s"] is None
        assert summ["alignment_clock"] is None
        assert summ["gate_eligible"] is False and summ["stream_time_measured"] is False
        assert summ["latency_reason"] and reason_frag in summ["latency_reason"]
        assert summ["e2e_paced_rtf"] is None
        assert summ["compute_rtf"] is not None  # unpaced compute is still reported as compute
        assert summ["feasible_for_selection"] is False
        assert any("unpaced" in r for r in summ["feasibility_reasons"])
        assert all(r["paced"] is False and r["latency"] is None and r["latency_reason"]
                   for r in summ["rows"])
    assert s3.CONFIGS["q6a4"].halo == "mean" and s3.CONFIGS["u24_control"].halo == "none"
    assert s3.CONFIGS["q6a4"].E == 10 and s3.CONFIGS["q8a6"].E == 14
    assert s3.CONFIGS["q5a3"].E == 8 and s3.CONFIGS["q6a3"].E == 9 and s3.CONFIGS["q5a4"].E == 9


def test_summarize_reports_empty_loop_incomplete_and_infeasible(manifest):
    pairs = dev_pairs(manifest)
    rows = make_rows(pairs, "q6a3", paced=True, lag=0.60, compute_rtf=0.25)
    rows[0]["empty"] = True
    rows[1]["loop_4gram"] = True
    summ = s3.summarize_baseline_config(
        s3.CONFIGS["q6a3"], rows[:29], paced=True, encoder_cache_dir="cache/q6",
        expected_keys=[f"{a}:{b}" for a, b in pairs])
    assert summ["complete_30"] is False and summ["n_clips"] == 29
    assert summ["empty_count"] == 1 and summ["loop_4gram_count"] == 1
    reasons = " ".join(summ["feasibility_reasons"])
    assert "incomplete" in reasons and "wall_lag_p50" in reasons and "compute_rtf" in reasons
    assert "empty_count=1" in reasons and "loop_4gram_count=1" in reasons
    assert summ["feasible_for_selection"] is False
    assert summ["checks"]["compute_rtf_le_0.20"] is False
    assert summ["checks"]["wall_lag_p50_le_0.56"] is False


def fake_summary(name, **overrides):
    cfg = s3.CONFIGS[name]
    is_cand = cfg.role == "candidate"
    base = {
        "name": name, "config": name, "role": cfg.role, "geometry": cfg.geometry,
        "core_q": cfg.core_q, "lookahead": cfg.lookahead, "E": cfg.E, "halo": cfg.halo,
        "status": "MEASURED", "measurement_label": "MEASURED", "n_clips": 30,
        "complete_30": True, "audio_s": 150.0,
        "primary_scorer": "hf_open_asr_leaderboard",
        "oasr_wer_percent": 5.0, "oasr_wer_fraction": 0.05,
        "dev_screen_wer_percent": 5.0, "oasr_wer": {"scorer": "hf_open_asr_leaderboard"},
        "raw_hf_wer_percent": 6.0, "raw_hf_wer_fraction": 0.06,
        "legacy_whisper_proxy_wer_percent": 6.5, "legacy_whisper_proxy": {"wer_percent": 6.5},
        "blank_rate": 0.6, "n_joins": 3000, "n_blank_joins": 1800,
        "empty_count": 0, "loop_4gram_count": 0, "collapse_count": 0,
        "detector_collapse_count": 0, "emitting_frame_recall": 0.6,
        "emitting_frame_token_recall": 0.6,
        "compute_rtf": 0.18 if is_cand else 0.19, "enc_rtf": 0.16,
        "e2e_paced_rtf": 1.0 if is_cand else None,
        "wall_lag_p50_s": 0.45 if is_cand else None,
        "wall_lag_p95_s": 0.50 if is_cand else None,
        "paced": is_cand, "paced_measured": is_cand,
        "alignment_clock": "model_clock" if is_cand else None,
        "gate_eligible": False, "gate_eligible_reason": "model_clock",
        "stream_time_measured": is_cand,
        "latency": {"wall_lag_p50_s": 0.45, "wall_lag_p95_s": 0.50} if is_cand else None,
        "latency_reason": None if is_cand else "unpaced",
        "checks": {"complete_30": True}, "feasible_step3_engineering": is_cand,
        "feasible_for_selection": is_cand, "feasibility_reasons": [],
        "encoder_cache_dir": f"cache/q{cfg.core_q}", "rows": [], "by_group": {},
    }
    base.update(overrides)
    return base


def test_selection_uses_oasr_not_raw_hf_or_legacy():
    summaries = {n: fake_summary(n) for n in s3.CONFIG_ORDER}
    # q5a3 has the worst raw HF / legacy proxy but the best primary OASR -> OASR must win
    summaries["q5a3"].update({"oasr_wer_percent": 4.0, "dev_screen_wer_percent": 4.0,
                              "raw_hf_wer_percent": 9.0, "legacy_whisper_proxy_wer_percent": 9.5})
    summaries["q6a3"].update({"oasr_wer_percent": 5.0, "dev_screen_wer_percent": 5.0,
                              "raw_hf_wer_percent": 4.0, "legacy_whisper_proxy_wer_percent": 4.0})
    summaries["q5a4"].update({"oasr_wer_percent": 6.0, "dev_screen_wer_percent": 6.0,
                              "raw_hf_wer_percent": 5.0})
    sel = s3.select_small_qa_candidate(summaries)
    assert sel["selected"] == "q5a3"
    assert sel["feasible_candidate_found"] is True
    assert sel["verdict"] == "SELECTED_FEASIBLE:q5a3"
    assert sel["primary_scorer"] == "hf_open_asr_leaderboard"
    assert sel["candidates"] == ["q5a3", "q6a3", "q5a4"]
    assert sel["diagnostics"] == ["q6a4", "q6a6", "q8a6"]
    assert sel["control"] == ["u24_control"]
    assert "selection_basis" in sel["ranking"][0]
    assert all(r["name"] not in ("q6a4", "q6a6", "q8a6", "u24_control") for r in sel["ranking"])


def test_selection_feasibility_gates_and_fallback():
    summaries = {n: fake_summary(n) for n in s3.CONFIG_ORDER}
    # q5a3 fails compute_rtf, q6a3 fails lag, q5a4 feasible -> choose q5a4 despite higher OASR
    summaries["q5a3"].update({"oasr_wer_percent": 3.0, "dev_screen_wer_percent": 3.0,
                              "compute_rtf": 0.25})
    summaries["q6a3"].update({"oasr_wer_percent": 4.0, "dev_screen_wer_percent": 4.0,
                              "wall_lag_p50_s": 0.60, "latency": {"wall_lag_p50_s": 0.60}})
    summaries["q5a4"].update({"oasr_wer_percent": 6.0, "dev_screen_wer_percent": 6.0})
    sel = s3.select_small_qa_candidate(summaries)
    assert sel["selected"] == "q5a4" and sel["verdict"] == "SELECTED_FEASIBLE:q5a4"
    rank = {r["name"]: r for r in sel["ranking"]}
    assert rank["q5a3"]["feasible"] is False and "compute_rtf" in " ".join(rank["q5a3"]["feasibility_reasons"])
    assert rank["q6a3"]["feasible"] is False and "wall_lag_p50" in " ".join(rank["q6a3"]["feasibility_reasons"])

    # none feasible -> flagged fallback, never silent feasibility claim
    summaries["q5a4"]["compute_rtf"] = 0.30
    sel2 = s3.select_small_qa_candidate(summaries)
    assert sel2["feasible_candidate_found"] is False
    assert sel2["verdict"] == "SELECTED_BEST_FALLBACK_NO_FEASIBLE_CANDIDATE:q5a3"
    assert sel2["selected"] == "q5a3"

    # empty/loop disqualifies feasibility; diagnostics + control never selected
    summaries2 = {n: fake_summary(n, oasr_wer_percent=5.0, dev_screen_wer_percent=5.0)
                  for n in s3.CONFIG_ORDER}
    summaries2["q5a3"].update({"oasr_wer_percent": 1.0, "empty_count": 1})
    summaries2["q6a3"]["loop_4gram_count"] = 1
    summaries2["q5a4"]["oasr_wer_percent"] = 5.5
    summaries2["q6a4"].update({"oasr_wer_percent": 0.5, "dev_screen_wer_percent": 0.5})
    summaries2["u24_control"].update({"oasr_wer_percent": 0.1, "dev_screen_wer_percent": 0.1})
    sel3 = s3.select_small_qa_candidate(summaries2)
    assert sel3["selected"] == "q5a4" and sel3["verdict"] == "SELECTED_FEASIBLE:q5a4"
    # if nothing is measured -> incomplete
    empty = {n: fake_summary(n, status="NOT_RUN", oasr_wer_percent=None, complete_30=False)
             for n in s3.CONFIG_ORDER}
    sel4 = s3.select_small_qa_candidate(empty)
    assert sel4["selected"] is None and sel4["verdict"] == "INCOMPLETE"
    assert s3.build_raw_best_geometry(None, empty) is None


# ---------------------------------------------------------------------------
# checkpoint / resume
# ---------------------------------------------------------------------------
def test_checkpoint_signature_roundtrip_resume_and_raw_text_retention(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (model_dir / name).write_bytes(b"x" * 16)
    man, _, _ = manifest_and_held()
    args = SimpleNamespace(quiet_cpu_max=25.0, quiet_timeout_s=120.0)
    sig_t = s3.timing_checkpoint_signature(model_dir=model_dir, cache_root=tmp_path / "cache",
                                           split_manifest=man, args=args)
    assert json.loads(json.dumps(sig_t)) == sig_t  # JSON-roundtrip stable (no tuples)
    ck = s3.make_checkpoint(tmp_path / "ckpt" / "timing", sig_t)
    row = _make_timing_rows()[0]
    ck.append(row)
    with (tmp_path / "ckpt" / "timing" / "rows.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"row_id": "truncated-tail"')  # tolerate truncated final line
    loaded = s3.make_checkpoint(tmp_path / "ckpt" / "timing", sig_t).load_rows()
    assert list(loaded) == [row["row_id"]]
    assert loaded[row["row_id"]]["p50_ms"] == row["p50_ms"]
    with pytest.raises(RuntimeError, match="different run signature"):
        s3.make_checkpoint(tmp_path / "ckpt" / "timing", {**sig_t, "reps": 9})

    sig_b = s3.baseline_checkpoint_signature(model_dir=model_dir, split_manifest=man,
                                              pacing_by_config=s3.pacing_by_config(False))
    assert json.loads(json.dumps(sig_b)) == sig_b
    ckb = s3.make_checkpoint(tmp_path / "ckpt" / "baseline", sig_b)
    pairs = dev_pairs(man)
    rows = make_rows(pairs, "q5a3", paced=True, hyp_fn=lambda i: (
        f"reference sentence number {i} alpha beta gamma delta epsilon zeta eta theta" if i else
        "different words entirely"))
    for r in rows:
        ckb.append(r)
    reloaded = s3.make_checkpoint(tmp_path / "ckpt" / "baseline", sig_b).load_rows()
    assert len(reloaded) == 30
    # raw refs/hypotheses survive checkpointing -> official OASR rescoring without inference
    refs = [reloaded[f"dev_screen:{a}:{b}:q5a3"]["ref"] for a, b in pairs]
    hyps = [reloaded[f"dev_screen:{a}:{b}:q5a3"]["hypothesis"] for a, b in pairs]
    rescored = eval_contract.oasr_wer(refs, hyps)["pooled_wer_percent"]
    summ = s3.summarize_baseline_config(
        s3.CONFIGS["q5a3"], list(reloaded.values()), paced=True, encoder_cache_dir="cache/q5",
        expected_keys=[f"{a}:{b}" for a, b in pairs])
    assert rescored == pytest.approx(summ["oasr_wer_percent"])
    assert all("ref" in r and "hypothesis" in r and "oasr_wer" in r and "raw_hf_wer" in r
               and "legacy_whisper_proxy" in r for r in reloaded.values())
    expected_ids = s3.expected_baseline_row_ids([{"key": f"{a}:{b}"} for a, b in pairs])
    q5a3_ids = {rid for rid in expected_ids if rid.endswith(":q5a3")}
    assert set(reloaded) == q5a3_ids


# ---------------------------------------------------------------------------
# assemble_result + Step-4 contract integration
# ---------------------------------------------------------------------------
def _assemble_full(manifest, *, pace_diagnostics=False, error=None, dry_run=False):
    pairs = dev_pairs(manifest)
    expected = [f"{a}:{b}" for a, b in pairs]
    pm = s3.pacing_by_config(pace_diagnostics)
    cdirs = s3.encoder_cache_dirs(Path("cache-root"))
    rows = []

    def hyp_fn(i):
        base = f"reference sentence number {i} alpha beta gamma delta epsilon zeta eta theta"
        return base if i % 4 else base.replace("alpha", "omega")

    for name in s3.CONFIG_ORDER:
        rows += make_rows(pairs, name, paced=pm[name], hyp_fn=hyp_fn,
                          compute_rtf=0.18 + (0.01 if name != "q5a3" else 0.0),
                          lag=0.45 + (0.1 if name == "q6a3" else 0.02))
        if name in ("q6a3", "q5a4"):
            for r in rows[-30:]:
                r["hypothesis"] = r["ref"]  # better OASR for these two (if paced feasible)
                r["oasr_wer"] = s3.score_ref_hyp(r["ref"], r["hypothesis"], fake_wn)["oasr_wer"]
        if name == "q6a3":
            for r in rows[-30:]:
                r["latency"]["wall_lag_p50_s"] = 0.60
                r["latency"]["wall_lag_p95_s"] = 0.65
                r["latency"]["token_lags_s"] = [0.60] * 20
    phase_ev = [
        {"phase": "timing", "ort_version": "1.22.0", "ort_version_asserted": True,
         "threads": 2, "threads_asserted": True, "heavy_lock_held": True, "lock_wait_s": 0.0,
         "min_free_bytes": s3.MIN_FREE_BYTES, "disk_preflight": [], "disk_ok": True,
         "one_encoder_session_asserted": True},
        {"phase": "baseline_q5", "ort_version": "1.22.0", "ort_version_asserted": True,
         "threads": 2, "threads_asserted": True, "heavy_lock_held": True, "lock_wait_s": 0.0,
         "min_free_bytes": s3.MIN_FREE_BYTES, "disk_preflight": [], "disk_ok": True,
         "one_encoder_session_asserted": True},
    ]
    timing_rows = [] if dry_run else _make_timing_rows({7: 70.0, 9: 64.0})
    return s3.assemble_result(
        split_manifest=manifest, timing_rows=timing_rows,
        baseline_rows=[] if dry_run else rows, phase_evidence=[] if dry_run else phase_ev,
        runtime=None if dry_run else {"ort_version": "1.22.0", "cpu": "test-cpu"},
        pacing_by_config=pm, encoder_cache_dir_by_config=cdirs, expected_dev_keys=expected,
        error=error, dry_run=dry_run, written_paths={"ckpt_dir": "ckpt", "out_json": "out.json"},
        model_evidence=None if dry_run else {"encoder_weights": "unmodified frozen encoder.int8.onnx"},
        session_guard_stats={"max_concurrent_encoder_sessions": 1,
                             "total_encoder_sessions_acquired": 2})


def test_assemble_result_full_schema_oasr_primary_and_completeness(manifest):
    res = _assemble_full(manifest, pace_diagnostics=False)
    json.dumps(res, allow_nan=False)
    assert res["complete"] is True and res["measurement_label"] == "MEASURED"
    assert res["primary_scorer"] == "hf_open_asr_leaderboard"
    assert res["scorer"] == "hf_open_asr_leaderboard"
    assert res["secondary_diagnostic_scorer"].startswith("raw_hf_wer")
    assert res["legacy_scorer"].startswith("whisper_proxy")
    # plan <=4% target is explicitly legacy Whisper-proxy only; no OASR threshold invented
    th = res["thresholds"]
    assert th["legacy_plan_whisper_proxy_target_percent"] == 4.0
    assert th["legacy_plan_target_applies_to"] == "legacy Whisper-proxy ONLY; NOT applied to OASR or raw HF"
    assert th["oasr_target_percent"] is None and th["raw_hf_target_percent"] is None
    # splits: stage0 + nested full book
    assert len(res["splits"]["calib_train"]) == 20 and len(res["splits"]["calib_dev"]) == 10
    assert len(res["splits"]["dev_screen"]) == 30
    assert len(res["split_book"]["calib_train"]) == 180 and len(res["split_book"]["calib_dev"]) == 40
    assert res["split_book"]["calib_train"][:20] == res["splits"]["calib_train"]
    assert res["split_book"]["calib_dev"][:10] == res["splits"]["calib_dev"]
    assert res["split_discipline"]["locked_eval_used_for_tuning"] is False
    assert res["locked_eval"]["run"] is False and res["locked_eval"]["tuned_on"] is False
    # all 7 configs: 6 tiny + U24 control; diagnostics/control latency null, reason present
    assert list(res["baseline"]["configs"]) == list(s3.CONFIG_ORDER)
    assert res["baseline"]["configs"]["q6a4"]["latency"] is None
    assert res["baseline"]["configs"]["q6a4"]["paced"] is False
    assert res["baseline"]["configs"]["q6a4"]["latency_reason"]
    assert res["baseline"]["configs"]["q6a6"]["latency"] is None
    assert res["baseline"]["configs"]["q8a6"]["latency"] is None
    u24 = res["baseline"]["u24_control"]
    assert u24["config"] == "u24_control" and u24["latency"] is None and u24["latency_reason"]
    assert u24["paced"] is False and u24["alignment_clock"] is None
    assert u24["oasr_wer_percent"] is not None and "NOT locked eval" in u24["note"]
    # paced candidates have real paced model-clock lag fields
    q5a3 = res["baseline"]["configs"]["q5a3"]
    assert q5a3["paced"] is True and q5a3["latency"] is not None
    assert q5a3["alignment_clock"] == "model_clock" and q5a3["stream_time_measured"] is True
    assert q5a3["gate_eligible"] is False and "model_clock" in q5a3["gate_eligible_reason"]
    # selection: q6a3/q5a4 have perfect OASR (0%) but q6a3 fails lag; q5a4 wins
    sel = res["small_qa_candidate_selection"]
    assert sel["selected"] == "q5a4" and sel["verdict"] == "SELECTED_FEASIBLE:q5a4"
    # RTS verdict is separate and reports both Q5/E7 and Q6/E9
    rts = res["rts_timing_verdict"]
    assert rts["q5_e7"]["verdict"] == "FIT" and rts["q6_e9"]["verdict"] == "FIT"
    assert rts["overall_verdict"] == "BOTH_Q5_E7_AND_Q6_E9_FIT"
    assert "reported separately from small-Q/A" in rts["label"]
    rb = res["raw_best_step3_geometry"]
    assert rb["name"] == "q5a4" and rb["core_q"] == 5 and rb["lookahead"] == 4
    assert rb["raw_dev_screen_oasr_wer_percent"] == pytest.approx(0.0)
    assert rb["dev_screen_blank_rate"] == rb["blank_rate"] == pytest.approx(0.6)
    assert rb["encoder_cache_dir"].endswith("q5")
    assert rb["paced"] is True and rb["alignment_clock"] == "model_clock"
    assert rb["gate_eligible"] is False
    assert "legacy_whisper_proxy_wer_percent" in rb
    assert res["raw_step3_baseline"] == rb
    # phase / runtime assertions auditable
    rt = res["runtime"]
    assert rt["ort_version"] == "1.22.0" and rt["ort_version_asserted"] is True
    assert rt["threads"] == 2 and rt["threads_asserted"] is True
    assert rt["heavy_lock_asserted_for_all_ort_phases"] is True
    assert rt["one_encoder_session_asserted"] is True and rt["max_concurrent_encoder_sessions"] == 1
    assert rt["min_free_bytes_required"] == 2 * 1024 ** 3
    assert res["timing"]["complete"] is True and res["timing"]["derived_ols_fit"]["used_for_verdicts"] is False


def test_assemble_result_pace_diagnostics_flag_makes_diagnostics_paced(manifest):
    res = _assemble_full(manifest, pace_diagnostics=True)
    for name in ("q6a4", "q6a6", "q8a6"):
        s = res["baseline"]["configs"][name]
        assert s["paced"] is True and s["latency"] is not None
        assert s["alignment_clock"] == "model_clock" and s["stream_time_measured"] is True
        assert s["gate_eligible"] is False
    assert res["baseline"]["configs"]["u24_control"]["latency"] is None  # control stays unpaced
    assert res["baseline"]["configs"]["u24_control"]["latency_reason"]


def test_assemble_result_error_and_dry_run_states(manifest):
    dry = _assemble_full(manifest, dry_run=True)
    assert dry["measurement_label"] == "NOT_MEASURED" and dry["complete"] is False
    assert dry["raw_best_step3_geometry"] is None and dry["raw_step3_baseline"] is None
    for name in s3.CONFIG_ORDER:
        s = dry["baseline"]["configs"][name]
        assert s["latency"] is None and s["latency_reason"]
        assert s["paced_measured"] is False and s["gate_eligible"] is False
    err = _assemble_full(manifest, error="boom")
    assert err["complete"] is False and err["measurement_label"] == "PARTIAL"
    assert err["error"] == "boom" and err["raw_best_step3_geometry"] is not None
    json.dumps(err, allow_nan=False)


@pytest.mark.skipif(jmt is None, reason="Step-4 contract module unavailable")
def test_step4_extract_step3_contract_reads_oasr_split_nested_cache_and_both_sizes(manifest):
    res = _assemble_full(manifest)
    inputs = synthetic_inputs()
    held = s3.locked_held_out_pairs(inputs["libri_meta"], inputs["long_meta"], inputs["canary_keys"])
    contract = jmt.extract_step3_contract(res, n_train=20, n_dev=10, held_out=held)
    rb = res["raw_best_step3_geometry"]
    assert (contract["core_q"], contract["lookahead"]) == (rb["core_q"], rb["lookahead"]) == (5, 4)
    assert contract["raw_dev_screen_oasr_wer_percent"] == pytest.approx(
        rb["raw_dev_screen_oasr_wer_percent"])
    assert contract["raw_blank_rate"] == pytest.approx(rb["blank_rate"])
    assert contract["encoder_cache_dir"] == rb["encoder_cache_dir"]
    assert contract["splits"]["calib_train"] == [tuple(p) for p in res["splits"]["calib_train"]][:20]
    assert contract["splits"]["calib_dev"] == [tuple(p) for p in res["splits"]["calib_dev"]][:10]
    assert contract["splits"]["dev_screen"] == [tuple(p) for p in res["splits"]["dev_screen"]]
    contract_full = jmt.extract_step3_contract(res, n_train=180, n_dev=40, held_out=held)
    assert len(contract_full["splits"]["calib_train"]) == 180
    assert len(contract_full["splits"]["calib_dev"]) == 40
    assert (contract_full["core_q"], contract_full["lookahead"]) == (5, 4)


# ---------------------------------------------------------------------------
# TinyRawMelAdapter + pacing clock + CLI dry-run / check-env
# ---------------------------------------------------------------------------
class _FakeTDTDecoder:
    """Tiny deterministic stand-in for se.TDTDecoder (no ORT)."""

    def __init__(self):
        self.tokens = [f"▁t{i}" for i in range(1024)] + ["<blk>"]
        self.joins = 0

    def run_dec(self, token, states):
        return np.zeros((1, 1, 640), dtype=np.float32), [states[0], states[1]]

    def join(self, enc_frame, dec_out):
        v = np.full(se.VOCAB + se.N_DUR, -5.0, dtype=np.float32)
        self.joins += 1
        if self.joins % 2 == 1:
            v[3] = 5.0       # non-blank token 3
        else:
            v[se.BLANK_ID] = 5.0
        v[se.VOCAB + 1] = 5.0  # duration skip=1
        return v


class _FakePacedEncoder:
    """Minimal StatefulParakeetEncoder-like object for adapter wiring tests only."""

    def __init__(self, Q=5, A=3):
        self.core_q = Q
        self.lookahead = A
        self.conv_halo = "none"
        self.left_cache = 128
        self.cache_window = 128
        self.mask_mode = "chunk_full"
        self.hide_lookahead_keys = False
        self.use_iobinding = True
        self.chunk0_lookahead = None
        self.reset()

    def reset(self):
        self._mel = np.zeros((se.N_MELS, 0), dtype=np.float32)
        self.n_mel = 0
        self.cache_len = 0
        self.n_chunks = 0
        self.finished = False

    def set_chunk_halo_policy(self, fn):
        self.policy = fn

    def _run_chunk(self, T_expected=None):
        E = self.core_q + int(self.lookahead)
        emitted = self.cache_len
        core = self.core_q if T_expected is None else min(self.core_q, max(1, T_expected - emitted))
        ch = se.ChunkResult(
            chunk=self.n_chunks, frames=np.zeros((core, se.ENC_DIM), dtype=np.float32),
            core=core, T_new=E, sub_start=0 if emitted == 0 else 1,
            cache_len_before=0, cache_len_after=emitted + core,
            pos_core=se.SUBSAMPLE * emitted, T_total=E,
            window_start_mel=0, window_end_mel=se.SUBSAMPLE * E, window_mel=se.SUBSAMPLE * E,
            audio_ready_s=(se.SUBSAMPLE * E * se.MEL_HOP) / float(se.SAMPLE_RATE),
            masked_frac=0.0, enc_s=0.01, emitted_before=emitted, emitted_after=emitted + core)
        self.cache_len = emitted + core
        self.n_chunks += 1
        return ch

    def feed_mel(self, mel_new):
        mel = np.asarray(mel_new, dtype=np.float32)
        self._mel = np.concatenate([self._mel, mel], axis=1)
        self.n_mel += mel.shape[1]
        out = []
        Q, A = self.core_q, int(self.lookahead)
        while self.n_mel >= se.SUBSAMPLE * (self.cache_len + Q + A):
            out.append(self._run_chunk(None))
        return out

    def finish(self):
        if self.finished:
            return []
        self.finished = True
        out = []
        T_expected = (self.n_mel + se.SUBSAMPLE - 1) // se.SUBSAMPLE
        while self.cache_len < T_expected:
            out.append(self._run_chunk(T_expected))
        return out


def test_tiny_adapter_extra_feed_frames_align_normalizer_chunk_boundaries():
    for name, first, stride in (("q5a3", 64, 40), ("q6a3", 72, 48), ("q5a4", 72, 40),
                                ("q6a4", 80, 48), ("q6a6", 96, 48), ("q8a6", 112, 64),
                                ("u24_control", 320, 128)):
        cfg = s3.CONFIGS[name]
        total = 700
        enc = _FakePacedEncoder(Q=cfg.core_q, A=cfg.lookahead)
        adapter = s3.TinyRawMelAdapter(enc, None, cfg, np.zeros((se.N_MELS, total), dtype=np.float32))
        try:
            got = adapter.extra_feed_frames(total)
            assert got[0] == first
            assert all(b - a == stride for a, b in zip(got, got[1:]))
            assert all(1 <= e <= total for e in got)
            # aligns every full-window end_mel = 8*((c+1)*Q + A)
            for c, e in enumerate(got):
                assert e == se.SUBSAMPLE * ((c + 1) * cfg.core_q + cfg.lookahead)
        finally:
            adapter.restore()
        assert getattr(enc, "_wave17_tap_owner", None) is None


def test_tiny_adapter_paced_cycle_records_chunks_tokens_and_restores_tap():
    cfg = s3.CONFIGS["q5a3"]
    Q, A = cfg.core_q, cfg.lookahead
    raw = (np.arange(se.N_MELS * 130, dtype=np.float32).reshape(se.N_MELS, 130) / 1000.0)
    dec = _FakeTDTDecoder()
    enc = _FakePacedEncoder(Q=Q, A=A)
    orig = enc._run_chunk
    adapter = s3.TinyRawMelAdapter(enc, dec, cfg, raw)
    clock = paced.FakeClock(100.0)
    tl = paced.Timeline(key="t", dataset="dev_screen", config="q5a3", rate=1.0, clock=clock,
                        measurement_label="SIMULATED")
    tl.begin()
    adapter.reset(tl)
    assert enc._run_chunk is not orig and enc._wave17_tap_owner is adapter
    # feed raw mel in 10-frame (100 ms) slices with fake clock time advancing 0.1 s per feed
    for pos in range(0, raw.shape[1], 10):
        clock.advance(0.1)
        adapter.feed(raw[:, pos:pos + 10])
    clock.advance(0.05)
    adapter.finish()
    now = clock.now()
    tl.record_finish(now, now)
    row = tl.finalize(raw_mel_frames=raw.shape[1], reset_s=0.0)
    assert len(adapter.chunks) >= 1
    assert adapter.chunks[0].tokens and adapter.chunks[0].raw_mel_max is not None
    assert adapter.join_recorder.n_joins > 0
    assert sum(adapter.join_recorder.duration_hist) == adapter.join_recorder.n_joins
    assert row["committed_text"] == adapter.tdt.text
    assert row["n_committed_tokens"] > 0
    assert len(tl.encoder_completions) >= 1
    assert all(c["enc_done_wall_s"] is not None for c in tl.chunks)
    assert row["compute_rtf"] is not None and row["e2e_rtf"] > 0
    adapter.restore()
    assert enc._run_chunk == orig and enc._wave17_tap_owner is None


def test_tiny_adapter_refuses_second_tap_and_wrong_Q():
    cfg = s3.CONFIGS["q5a3"]
    raw = np.zeros((se.N_MELS, 100), dtype=np.float32)
    enc = _FakePacedEncoder(Q=5, A=3)
    a1 = s3.TinyRawMelAdapter(enc, None, cfg, raw)
    with pytest.raises(RuntimeError, match="already has"):
        s3.TinyRawMelAdapter(enc, None, cfg, raw)
    a1.restore()
    with pytest.raises(ValueError, match="core_q"):
        s3.TinyRawMelAdapter(_FakePacedEncoder(Q=6, A=3), None, cfg, raw)


def test_cli_threads_rejected_without_ort_or_lock(tmp_path, capsys):
    with mock.patch.object(s3, "HeavyLock", side_effect=AssertionError("heavy lock touched")), \
            mock.patch.object(s3, "collect_split_inputs", side_effect=AssertionError("split touched")), \
            mock.patch.object(s3, "_installed_ort_version", side_effect=AssertionError("ORT touched")):
        rc = s3.main(["--threads", "4", "--out-json", str(tmp_path / "o.json"),
                      "--split-json", str(tmp_path / "s.json"), "--ckpt-dir", str(tmp_path / "c"),
                      "--cache-dir", str(tmp_path / "cache"), "--model-dir", str(tmp_path / "m")])
    assert rc == 2
    assert "threads must be exactly 2" in capsys.readouterr().err
    args = s3.parse_args([])
    assert Path(args.out_json).name == "wave17_step3_small_e_baseline.json"
    assert args.threads == 2 and args.pace_diagnostics is False
    assert args.check_env is False and args.dry_run is False
    assert s3.parse_args(["--pace-diagnostics"]).pace_diagnostics is True


def test_dry_run_writes_null_plan_without_ort_or_lock(tmp_path, capsys):
    inputs = synthetic_inputs()
    out = tmp_path / "dry.json"
    split_json = tmp_path / "splits.json"
    argv = ["--dry-run", "--out-json", str(out), "--split-json", str(split_json),
            "--ckpt-dir", str(tmp_path / "ckpt"), "--cache-dir", str(tmp_path / "cache"),
            "--model-dir", str(tmp_path / "model")]
    with mock.patch.object(s3, "collect_split_inputs", return_value=inputs), \
            mock.patch.object(s3, "HeavyLock", side_effect=AssertionError("heavy lock touched")), \
            mock.patch.object(s3, "_installed_ort_version", side_effect=AssertionError("ORT touched")):
        rc = s3.main(argv)
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["measurement_label"] == "NOT_MEASURED" and doc["complete"] is False
    assert doc["gate_verdict"] == "DIAGNOSTIC" and doc["error"] is None
    assert doc["primary_scorer"] == "hf_open_asr_leaderboard"
    assert doc["timing"]["complete"] is False and doc["timing"]["rows"] == []
    assert doc["raw_best_step3_geometry"] is None and doc["raw_step3_baseline"] is None
    assert doc["small_qa_candidate_selection"]["selected"] is None
    assert doc["runtime"]["ep"] == "NOT_RUN_NO_ORT"
    assert doc["runtime"]["ort_version_asserted"] is False
    assert split_json.exists()
    assert len(doc["splits"]["calib_train"]) == 20 and len(doc["split_book"]["calib_train"]) == 180
    assert len(doc["splits"]["dev_screen"]) == 30
    plan = doc["dry_run_plan"]
    assert plan["paced_configs"] == ["q5a3", "q6a3", "q5a4"]
    assert plan["unpaced_configs"] == ["q6a4", "q6a6", "q8a6", "u24_control"]
    assert plan["planned_total_rows"] == len(s3.TIMING_E) + 7 * 30
    for name in s3.CONFIG_ORDER:
        s = doc["baseline"]["configs"][name]
        assert s["latency"] is None and s["latency_reason"]
        assert s["paced_measured"] is False
    # --pace-diagnostics marks the three diagnostic geometries as planned-paced
    out2 = tmp_path / "dry2.json"
    argv2 = ["--dry-run", "--pace-diagnostics", "--out-json", str(out2),
             "--split-json", str(split_json), "--ckpt-dir", str(tmp_path / "ckpt"),
             "--cache-dir", str(tmp_path / "cache"), "--model-dir", str(tmp_path / "model")]
    with mock.patch.object(s3, "collect_split_inputs", return_value=inputs), \
            mock.patch.object(s3, "HeavyLock", side_effect=AssertionError("heavy lock touched")):
        rc2 = s3.main(argv2)
    assert rc2 == 0
    doc2 = json.loads(out2.read_text(encoding="utf-8"))
    assert doc2["dry_run_plan"]["paced_configs"] == ["q5a3", "q6a3", "q5a4", "q6a4", "q6a6", "q8a6"]
    assert doc2["dry_run_plan"]["unpaced_configs"] == ["u24_control"]


def test_check_env_reports_capabilities_without_ort_or_lock(tmp_path, capsys):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"):
        (model / name).write_bytes(b"x" * 32)
    with mock.patch.object(s3, "HeavyLock", side_effect=AssertionError("heavy lock touched")), \
            mock.patch.object(s3, "_installed_ort_version", side_effect=AssertionError("ORT touched")), \
            mock.patch.object(s3, "collect_split_inputs", side_effect=AssertionError("split touched")):
        rc = s3.main(["--check-env", "--model-dir", str(model), "--cache-dir", str(tmp_path / "cache"),
                      "--out-json", str(tmp_path / "o.json"), "--split-json", str(tmp_path / "s.json"),
                      "--ckpt-dir", str(tmp_path / "ckpt")])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["required_ort_version"] == "1.22.0"
    assert payload["threads"] == 2
    assert payload["primary_scorer"] == "hf_open_asr_leaderboard"
    assert payload["model_files"]["encoder"]["exists"] is True
    assert payload["pacing_by_config_default"] == {
        "q5a3": True, "q6a3": True, "q5a4": True, "q6a4": False, "q6a6": False,
        "q8a6": False, "u24_control": False}
    assert set(payload["cache_hits_by_q"]) == {"5", "6", "8", "16"}
    assert payload["timing_E"] == [5, 6, 7, 8, 9, 10, 12, 14]


def test_run_timing_phase_fakes_assert_preflight_guard_and_checkpoint(tmp_path):
    paths = s3.RunPaths(tmp_path / "out.json", tmp_path / "split.json", tmp_path / "ckpt",
                        tmp_path / "cache", tmp_path / "model")
    paths.cache_root.mkdir(parents=True)
    enc_path = tmp_path / "encoder.int8.onnx"
    enc_path.write_bytes(b"x" * 8)
    args = SimpleNamespace(threads=2, quiet_cpu_max=25.0, quiet_timeout_s=120.0)
    lock = SimpleNamespace(wait_s=0.75)
    guard = s3.EncoderSessionGuard()

    class FakeCkpt:
        def __init__(self):
            self.rows = []

        def append(self, row):
            self.rows.append(row)

    ckpt = FakeCkpt()
    done = {}
    calls = {}

    def fake_build(enc_path, **kw):
        calls["build"] = {"enc_path": enc_path, **kw}
        return object()

    def fake_make(session, **kw):
        calls["encoder"] = kw
        return SimpleNamespace(kw=kw)

    def fake_measure(encoder, mel_long, *, e_values, quiet_fn, rss_fn, peak_fn):
        calls["measure"] = {"e_values": list(e_values), "mel_shape": mel_long.shape}
        return [{"row_id": f"timing:E{e}", "E": e, "n": 10} for e in e_values]

    rows, ev = s3.run_timing_phase(
        paths=paths, enc_path=enc_path, mel_long=np.zeros((se.N_MELS, 100), dtype=np.float32),
        pending_e=[5, 7], ckpt=ckpt, done=done, args=args, lock=lock, guard=guard,
        build_session=fake_build, make_encoder=fake_make,
        ort_version_getter=lambda: "1.22.0",
        usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES),
        measure_fn=fake_measure)
    assert [r["row_id"] for r in rows] == ["timing:E5", "timing:E7"]
    assert set(done) == {"timing:E5", "timing:E7"} and len(ckpt.rows) == 2
    assert calls["build"]["lookahead_q"] == 5 and calls["build"]["threads"] == 2
    assert calls["build"]["graph_opts"] == s3.GRAPH_OPTS
    assert calls["build"]["cache_dir"] is None
    assert ev["encoder_cache"]["memory_only"] is True
    assert calls["encoder"]["core_q"] == 5 and calls["encoder"]["conv_halo"] == "mean"
    assert calls["measure"]["e_values"] == [5, 7]
    assert ev["phase"] == "timing" and ev["ort_version"] == "1.22.0"
    assert ev["threads"] == 2 and ev["heavy_lock_held"] is True and ev["lock_wait_s"] == 0.75
    assert ev["rows_run"] == 2 and ev["encoder_cache_dir"] is None
    st = guard.stats()
    assert st["max_concurrent_encoder_sessions"] == 1 and st["total_encoder_sessions_acquired"] == 1
    # wrong ORT version is refused before any session is acquired
    guard2 = s3.EncoderSessionGuard()
    with pytest.raises(s3.OrtVersionError):
        s3.run_timing_phase(
            paths=paths, enc_path=enc_path, mel_long=np.zeros((se.N_MELS, 10), dtype=np.float32),
            pending_e=[5], ckpt=ckpt, done={}, args=args, lock=lock, guard=guard2,
            build_session=fake_build, make_encoder=fake_make,
            ort_version_getter=lambda: "1.27.0",
            usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES), measure_fn=fake_measure)
    assert guard2.stats()["total_encoder_sessions_acquired"] == 0


def test_run_baseline_q_phase_fakes_groups_by_config_pacing_and_single_session(tmp_path):
    paths = s3.RunPaths(tmp_path / "out.json", tmp_path / "split.json", tmp_path / "ckpt",
                        tmp_path / "cache", tmp_path / "model")
    paths.cache_root.mkdir(parents=True)
    enc_path = tmp_path / "encoder.int8.onnx"
    enc_path.write_bytes(b"x" * 8)
    args = SimpleNamespace(threads=2, _pacing_by_config={"q5a3": True, "q5a4": False})
    lock = SimpleNamespace(wait_s=0.0)
    guard = s3.EncoderSessionGuard()

    class FakeCkpt:
        def __init__(self):
            self.rows = []

        def append(self, row):
            self.rows.append(row)

    ckpt = FakeCkpt()
    done = {}
    items = [{"key": "test-clean:1", "raw_mel": np.zeros((se.N_MELS, 80), dtype=np.float32)},
             {"key": "test-clean:2", "raw_mel": np.zeros((se.N_MELS, 90), dtype=np.float32)}]
    pending = [(s3.CONFIGS["q5a3"], items[0]), (s3.CONFIGS["q5a3"], items[1]),
               (s3.CONFIGS["q5a4"], items[0])]
    calls = {"build": 0, "encoders": [], "paced": [], "unpaced": [], "tdt": 0}

    def fake_build(enc_path, **kw):
        calls["build"] += 1
        calls["build_kw"] = kw
        return object()

    def fake_make(session, **kw):
        calls["encoders"].append(kw)
        return SimpleNamespace(kw=kw)

    def fake_tdt(model_dir, threads):
        calls["tdt"] += 1
        assert threads == 2
        return object()

    def fake_paced(encoder, tdt, session, raw, item, cfg, wn, clock=None):
        calls["paced"].append((cfg.name, item["key"], encoder.kw["lookahead"]))
        return {"row_id": f"dev_screen:{item['key']}:{cfg.name}", "config": cfg.name,
                "key": item["key"], "paced": True,
                "latency": {"wall_lag_p50_s": 0.45, "wall_lag_p95_s": 0.5},
                "oasr_wer_percent": 5.0, "raw_hf_wer_percent": 6.0, "blank_rate": 0.6,
                "empty": False, "loop_4gram": False, "compute_rtf": 0.18}

    def fake_unpaced(encoder, tdt, session, raw, item, cfg, wn, *, latency_reason):
        calls["unpaced"].append((cfg.name, item["key"], latency_reason))
        return {"row_id": f"dev_screen:{item['key']}:{cfg.name}", "config": cfg.name,
                "key": item["key"], "paced": False, "latency": None,
                "latency_reason": latency_reason, "oasr_wer_percent": 5.0,
                "raw_hf_wer_percent": 6.0, "blank_rate": 0.6, "empty": False,
                "loop_4gram": False, "compute_rtf": 0.18}

    rows, ev = s3.run_baseline_q_phase(
        paths=paths, q=5, pending=pending, ckpt=ckpt, done=done, args=args, lock=lock,
        guard=guard, enc_path=enc_path, build_session=fake_build, make_encoder=fake_make,
        tdt_decoder_factory=fake_tdt, wn_getter=lambda: fake_wn,
        ort_version_getter=lambda: "1.22.0",
        usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES),
        paced_fn=fake_paced, unpaced_fn=fake_unpaced)
    assert calls["build"] == 1 and calls["build_kw"]["lookahead_q"] == 5
    assert calls["tdt"] == 1
    assert [c["lookahead"] for c in calls["encoders"]] == [3, 4]  # one encoder wrapper per config
    assert [c["conv_halo"] for c in calls["encoders"]] == ["mean", "mean"]
    assert calls["paced"] == [("q5a3", "test-clean:1", 3), ("q5a3", "test-clean:2", 3)]
    assert [x[0] for x in calls["unpaced"]] == ["q5a4"]
    assert "diagnostic-only geometry" in calls["unpaced"][0][2]
    assert len(rows) == 3 and len(ckpt.rows) == 3 and len(done) == 3
    assert ev["phase"] == "baseline_q5" and ev["rows_run"] == 3
    assert ev["configs"] == ["q5a3", "q5a4"]
    st = guard.stats()
    assert st["max_concurrent_encoder_sessions"] == 1 and st["total_encoder_sessions_acquired"] == 1
    # missing Whisper normalizer fails loudly after cleanup, never runs rows
    guard2 = s3.EncoderSessionGuard()
    with pytest.raises(RuntimeError, match="Whisper EnglishTextNormalizer unavailable"):
        s3.run_baseline_q_phase(
            paths=paths, q=5, pending=pending[:1], ckpt=ckpt, done={}, args=args, lock=lock,
            guard=guard2, enc_path=enc_path, build_session=fake_build, make_encoder=fake_make,
            tdt_decoder_factory=fake_tdt, wn_getter=lambda: None,
            ort_version_getter=lambda: "1.22.0",
            usage=lambda _p: SimpleNamespace(free=s3.MIN_FREE_BYTES),
            paced_fn=fake_paced, unpaced_fn=fake_unpaced)
    assert guard2.stats()["active_encoder_sessions"] == 0
    assert guard2.stats()["total_encoder_sessions_acquired"] == 1


def test_split_error_writes_minimal_error_json(tmp_path, capsys):
    out = tmp_path / "err.json"
    with mock.patch.object(s3, "collect_split_inputs", side_effect=FileNotFoundError("no parquet")), \
            mock.patch.object(s3, "HeavyLock", side_effect=AssertionError("heavy lock touched")):
        rc = s3.main(["--out-json", str(out), "--split-json", str(tmp_path / "s.json"),
                      "--ckpt-dir", str(tmp_path / "c"), "--cache-dir", str(tmp_path / "cache"),
                      "--model-dir", str(tmp_path / "m")])
    assert rc == 2
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["measurement_label"] == "NOT_MEASURED" and doc["complete"] is False
    assert doc["gate_verdict"] == "BLOCKED" and "split error" in doc["error"]


def test_chunk_work_seconds_uses_paced_chunk_records_not_missing_top_level_keys():
    chunks = [{"enc_s": 0.25, "dec_s": 0.01}, {"enc_s": 0.5}, {"dec_s": 0.02}]
    enc, dec = s3.chunk_work_seconds(chunks)
    assert enc == pytest.approx(0.75)
    assert dec == pytest.approx(0.03)
    assert s3.chunk_work_seconds([]) == (0.0, 0.0)
