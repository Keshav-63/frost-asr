from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as ds  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


class FakeTDT:
    def __init__(self, *, next_frame=8, emit_map=None, recorder=None):
        self.next_frame = next_frame
        self.n_frames = next_frame
        self.joins = 4
        self.tf = 1
        self.dec_out = np.array([3.0, 4.0], dtype=np.float32)
        self.states = [np.array([5.0], dtype=np.float32)]
        self.pieces = ["▁core"]
        self.trace = [{"index": 0, "frame": 6, "token": 90, "piece": "▁core", "t_s": 0.56}]
        self.last_feed_stats = {"stable": True}
        self.last_join_stats = {"stable": True}
        self.emit_map = emit_map or {}
        self.recorder = recorder
        self.feed_calls = 0

    @property
    def text(self):
        return "".join(self.pieces).replace("▁", " ").strip()

    def snapshot_state(self):
        return copy.deepcopy({
            "next_frame": self.next_frame, "n_frames": self.n_frames, "joins": self.joins,
            "tf": self.tf, "dec_out": self.dec_out, "states": self.states,
            "pieces": self.pieces, "trace": self.trace,
            "last_feed_stats": self.last_feed_stats, "last_join_stats": self.last_join_stats,
        })

    def restore_state(self, state):
        state = copy.deepcopy(state)
        for key, value in state.items():
            setattr(self, key, value)

    def _join(self, enc_frame, dec_out):
        return np.zeros(1030, dtype=np.float32)

    def feed(self, frames):
        self.feed_calls += 1
        self.n_frames += len(frames)
        emitted = []
        while self.next_frame < self.n_frames:
            frame = self.next_frame
            self._join(None, self.dec_out)
            self.joins += 1
            if self.recorder is not None:
                self.recorder.n_joins += 1
                self.recorder.duration_hist[2] += 1
            if frame in self.emit_map:
                token, piece = self.emit_map[frame]
                rec = {"index": len(self.pieces), "frame": frame, "token": token,
                       "piece": piece, "t_s": (frame + 1) * 0.08}
                self.pieces.append(piece)
                self.trace.append(rec)
                emitted.append(rec)
                self.dec_out = self.dec_out + 1
                self.tf += 1
            self.next_frame = frame + 2  # duration skip may cross a short lookahead boundary
        self.last_feed_stats = {"stable": False}
        self.last_join_stats = {"stable": False}
        return emitted


class FakeRecorder:
    def __init__(self):
        self.n_joins = 4
        self.n_blank = 2
        self.duration_hist = [1, 0, 0, 0, 0]


def _state(tdt):
    return tdt.snapshot_state()


def _assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        a, b = actual[key], expected[key]
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, list) and a and isinstance(a[0], np.ndarray):
            assert len(a) == len(b)
            for av, bv in zip(a, b):
                np.testing.assert_array_equal(av, bv)
        else:
            assert a == b, key


def test_speculate_restores_tdt_and_join_stats_after_duration_skip():
    recorder = FakeRecorder()
    tdt = FakeTDT(emit_map={8: (11, "▁hello"), 10: (12, "▁world")}, recorder=recorder)
    before = _state(tdt)
    recorder_before = copy.deepcopy(recorder.__dict__)
    times = iter((10.0, 10.005))

    batch = lp.speculate_lookahead(
        tdt, np.zeros((6, 1024), dtype=np.float32), chunk_index=2, emitted_before=8,
        timer=lambda: next(times), join_recorder=recorder)

    assert batch.decode_s == pytest.approx(0.005)
    assert [(t["frame"], t["local_j"], t["horizon"], t["chunk_index"]) for t in batch.tokens] == [
        (8, 0, 5, 2), (10, 2, 3, 2)]
    assert [t["token"] for t in batch.tokens] == [11, 12]
    _assert_state_equal(_state(tdt), before)
    assert recorder.__dict__ == recorder_before


def test_speculate_empty_and_short_tail_has_no_side_effects():
    tdt = FakeTDT(emit_map={9: (13, "x")})
    before = _state(tdt)
    empty = lp.speculate_lookahead(tdt, np.zeros((0, 1024), dtype=np.float32),
                                   chunk_index=1, emitted_before=8)
    assert empty.tokens == [] and empty.decode_s == 0.0
    assert tdt.feed_calls == 0
    short = lp.speculate_lookahead(tdt, np.zeros((2, 1024), dtype=np.float32),
                                   chunk_index=2, emitted_before=8)
    assert short.tokens == []
    assert tdt.feed_calls == 1  # short tail is safe even when duration skips beyond it
    _assert_state_equal(_state(tdt), before)


def test_event_lags_use_actual_completion_wall_clock():
    tokens = [
        {"frame": 9, "token": 1, "piece": "▁hello", "t_s": 0.80},
        {"frame": 10, "token": 2, "piece": "▁world", "t_s": 0.88},
    ]
    event = lp.build_preview_event(
        "dev_screen:x", 3, tokens, encoder_start=8, encoder_end=14,
        next_core_start=16, next_core_end=24, event_wall_s=2.0)
    assert event["text"] == "hello world"
    assert event["alignment_clock"] == "model_clock"
    assert event["gate_eligible"] is False
    assert event["event_wall_s"] == 2.0
    assert [t["lag_s"] for t in event["tokens"]] == [1.2, 1.12]
    assert (event["encoder_start"], event["encoder_end"]) == (8, 14)
    assert (event["next_core_start"], event["next_core_end"]) == (16, 24)


def test_survival_uses_lcs_inside_next_core_region():
    events = [{"next_core_start": 16, "next_core_end": 24, "tokens": [
        {"frame": 16, "token": 1, "horizon": 5},
        {"frame": 17, "token": 2, "horizon": 2},
        {"frame": 18, "token": 3, "horizon": 0},
    ]}]
    committed = [
        {"frame": 15, "token": 3},  # outside next core: must not help the preview
        {"frame": 16, "token": 1}, {"frame": 17, "token": 2}, {"frame": 18, "token": 4},
    ]
    result = lp.preview_survival(events, committed)
    assert result["by_horizon"]["0"] == {"matched": 2, "n": 3, "survival": 2 / 3}
    assert result["by_horizon"]["1"] == {"matched": 2, "n": 2, "survival": 1.0}
    assert result["by_horizon"]["5"] == {"matched": 1, "n": 1, "survival": 1.0}
    assert result["pooled"] == {"matched": 2, "n": 3, "survival": 2 / 3}


def test_final_identity_requires_text_ids_and_frames():
    baseline = {"hypothesis": "a b", "committed_ids": [1, 2],
                "trace": [{"frame": 3, "token": 1}, {"frame": 4, "token": 2}]}
    same = dict(baseline)
    assert lp.final_identity(same, baseline) == {
        "text": True, "token_ids": True, "frames": True, "passed": True}
    bad_id = {"hypothesis": "a b", "committed_ids": [1, 9], "trace": baseline["trace"]}
    assert lp.final_identity(bad_id, baseline)["token_ids"] is False
    bad_frame = {"hypothesis": "a b", "committed_ids": [1, 2],
                 "trace": [{"frame": 3, "token": 1}, {"frame": 8, "token": 2}]}
    result = lp.final_identity(bad_frame, baseline)
    assert result["frames"] is False and result["passed"] is False


def _full_chunk():
    chunk = se.ChunkResult(
        chunk=0, frames=np.zeros((8, 1024), dtype=np.float32), core=8, T_new=14,
        sub_start=0, cache_len_before=0, cache_len_after=8, pos_core=0, T_total=14,
        window_start_mel=0, window_end_mel=112, window_mel=112, audio_ready_s=1.12,
        masked_frac=0.0, enc_s=0.01, emitted_before=0, emitted_after=8)
    chunk.full_frames = np.zeros((14, 1024), dtype=np.float32)
    chunk.lookahead_frames = np.zeros((6, 1024), dtype=np.float32)
    return chunk


def _adapter():
    enc = object.__new__(e1a.LookaheadEncoder)
    enc.core_q = 8
    enc._wave17_tap_owner = None
    enc._run_chunk = lambda *args, **kwargs: None
    tdt = FakeTDT(next_frame=0, emit_map={2: (1, "▁core"), 8: (2, "▁preview")})
    tdt.joins = 0
    adapter = ds.DualStatePreviewAdapter(
        enc, object(), s3.CONFIGS["q8a6"], np.zeros((128, 112), dtype=np.float32),
        segment_id="test-clean:0")
    adapter.tdt = tdt
    adapter.join_recorder = s3.JoinStatsRecorder()
    adapter.join_recorder.install(tdt)
    adapter.chunks = []
    adapter.timeline = SimpleNamespace(
        start_abs=10.0, clock=SimpleNamespace(now=lambda: 12.4),
        on_chunk=lambda chunk: None)
    return adapter, enc


def test_adapter_captures_six_rows_after_stable_core():
    adapter, _ = _adapter()
    adapter._consume([_full_chunk()])
    assert len(adapter.preview_events) == 1
    event = adapter.preview_events[0]
    assert event["event_wall_s"] == pytest.approx(2.4)
    assert (event["encoder_start"], event["encoder_end"]) == (8, 14)
    assert (event["next_core_start"], event["next_core_end"]) == (8, 14)
    assert [t["frame"] for t in event["tokens"]] == [8]
    assert (event["tokens"][0]["local_j"], event["tokens"][0]["horizon"]) == (0, 5)
    assert event["tokens"][0]["piece"] == "▁preview"
    assert event["text"] == "preview"
    assert [t["piece"] for t in adapter.tdt.trace] == ["▁core", "▁core"]
    assert adapter.join_recorder.n_joins == adapter.tdt.joins


def test_adapter_restores_encoder_tap_and_keeps_preview_events():
    adapter, enc = _adapter()
    adapter._consume([_full_chunk()])
    adapter._tap_installed = True
    adapter.restore()
    assert enc._wave17_tap_owner is None
    assert len(adapter.preview_events) == 1


def test_evaluate_paced_item_defaults_to_stock_adapter(monkeypatch):
    created = []

    class FakeAdapter:
        def __init__(self, *args):
            self.tdt = SimpleNamespace(text="", trace=[])
            self.join_recorder = object()
            self.chunks = []
            self.restored = False
            created.append(self)

        def restore(self):
            self.restored = True

    monkeypatch.setattr(s3, "TinyRawMelAdapter", FakeAdapter)
    monkeypatch.setattr(s3.paced, "run_paced_utterance", lambda *args, **kwargs: {
        "committed_text": "", "committed_tokens": [],
        "committed_token_lag_s_stats": {"p50": None, "p95": None},
        "TTFT_wall_s": None, "eos_finalize_s": None, "late_feed_count": 0,
        "max_feed_lateness_s": 0.0, "fell_behind_audio": False, "feeds": [],
        "chunks": [], "compute_s": 0.0, "enc_rtf": 0.0, "dec_rtf": 0.0,
        "compute_rtf": 0.0, "e2e_rtf": 0.0, "wall_s": 0.0,
    })
    monkeypatch.setattr(s3, "compute_offline_teacher", lambda *args: {})
    monkeypatch.setattr(s3, "_common_row_fields", lambda *args: {"hypothesis": ""})
    monkeypatch.setattr(s3.e2e, "normalized_running_mel", lambda *args: args[0])
    row = s3.evaluate_paced_item(
        object(), object(), object(), np.zeros((128, 112), dtype=np.float32),
        {"key": "x", "ref": "", "dur_s": 1.12}, s3.CONFIGS["q8a6"], None)
    assert row["hypothesis"] == ""
    assert len(created) == 1 and created[0].restored is True


def _validation_row(key, *, compute_s=0.1, identity=True):
    event = lp.build_preview_event(
        key, 0, [{"frame": 8, "token": 2, "piece": "▁x", "t_s": 0.72,
                  "horizon": 5, "local_j": 0, "chunk_index": 0}],
        encoder_start=8, encoder_end=14, next_core_start=8, next_core_end=16,
        event_wall_s=1.0)
    return {
        "key": key, "ref": "A", "hypothesis": "A", "committed_ids": [1],
        "trace": [{"frame": 0, "token": 1, "piece": "▁A", "t_s": 0.08}],
        "T_expected": 16, "chunks": [{
            "chunk": 0, "core": 8, "T_new": 14, "emitted_before": 0,
            "emitted_after": 8, "visible_wall_s": 0.5,
        }],
        "audio_s": 1.0, "compute_s": compute_s,
        "final_identity": {"passed": identity}, "preview_events": [event],
        "preview_survival": lp.preview_survival([event], [{"frame": 8, "token": 2}]),
        "preview_decode_s": 0.001, "empty": False, "loop_4gram": False,
    }


def test_smoke_selects_longest_dev_row_without_new_dataset():
    items = [{"key": "a", "dur_s": 2.0}, {"key": "b", "dur_s": 20.0},
             {"key": "c", "dur_s": 5.0}]
    assert ds.select_smoke_item(items)["key"] == "b"


def test_checkpoint_rejects_changed_preview_contract(tmp_path):
    manifest = {"splits": {"dev_screen": [["test-clean", 1]]}, "seed": 7}
    kwargs = {"manifest": manifest, "model_fingerprint": {"encoder": "frozen"}}
    sig = ds.preview_checkpoint_signature(**kwargs, baseline_sha256="baseline-a")
    ckpt = s3.paced.Checkpoint(tmp_path / "ckpt", sig)
    ckpt.append({"row_id": "x", "value": 1})
    s3.paced.Checkpoint(tmp_path / "ckpt", sig).load_rows()
    changed = ds.preview_checkpoint_signature(**kwargs, baseline_sha256="baseline-b")
    with pytest.raises(RuntimeError, match="different run signature"):
        s3.paced.Checkpoint(tmp_path / "ckpt", changed)


def test_result_fails_closed_on_final_identity_or_rtf_regression():
    good = ds.assemble_validation_result(
        [_validation_row("a"), _validation_row("b")], expected_keys=["a", "b"], smoke_only=False)
    assert good["complete"] is True and good["verdict"] == "PASS"
    assert good["preview"]["lag_stats"]["p50"] == 0.28
    assert good["preview"]["preview_word_wer"] is None
    assert "no independent" in good["preview"]["preview_word_wer_reason"]
    bad_identity = ds.assemble_validation_result(
        [_validation_row("a", identity=False)], expected_keys=["a"], smoke_only=True)
    assert bad_identity["complete"] is False and bad_identity["verdict"] == "FAIL"
    bad_rtf = ds.assemble_validation_result(
        [_validation_row("a", compute_s=0.5)], expected_keys=["a"], smoke_only=True)
    assert bad_rtf["complete"] is False and bad_rtf["verdict"] == "FAIL"
    assert bad_rtf["gates"]["compute_rtf_le_0_20"] is False


def test_locked_eval_is_not_exposed():
    args = ds.parse_args([])
    assert args.smoke_only is False
    assert not hasattr(args, "run_locked_eval")
    with pytest.raises(SystemExit):
        ds.parse_args(["--run-locked-eval"])
    result = ds.assemble_validation_result([_validation_row("a")], expected_keys=["a"], smoke_only=True)
    assert result["locked_eval_allowed"] is False and result["locked_eval_run"] is False


def test_frozen_split_load_does_not_require_missing_wavefront_metadata(tmp_path):
    pairs = [["test-clean", i] for i in range(20)] + [["test-other", i] for i in range(10)]
    manifest = {"schema_version": "wave17.split.v1", "seed": 7,
                "splits": {"dev_screen": pairs}, "split_book": {"dev_screen": pairs},
                "disjoint": True}
    path = tmp_path / "split.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = ds.load_frozen_split(path)
    assert loaded["loaded_from"] == str(path)
    assert len(loaded["splits"]["dev_screen"]) == 30


def test_frozen_split_rejects_non_disjoint_or_wrong_dev_composition(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"splits": {"dev_screen": []}, "disjoint": False}), encoding="utf-8")
    with pytest.raises(s3.SplitDisciplineError):
        ds.load_frozen_split(path)


def test_baseline_loader_prefers_full_trace_checkpoint_and_requires_frames(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"summary": {"rows": [{"key": "x", "hypothesis": "a"}]}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="frame traces"):
        ds.load_baseline_rows(baseline, tmp_path / "missing.jsonl")
    full = tmp_path / "rows.jsonl"
    row = {"key": "x", "hypothesis": "a", "committed_ids": [1],
           "trace": [{"frame": 3, "token": 1}]}
    full.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert ds.load_baseline_rows(baseline, full)["x"]["trace"][0]["frame"] == 3


def test_capture_gate_rejects_empty_partial_and_bad_horizon():
    missing = _validation_row("a")
    missing["preview_events"] = []
    result = ds.assemble_validation_result([missing], expected_keys=["a"], smoke_only=True)
    assert result["gates"]["preview_capture_complete"] is False
    bad = _validation_row("a")
    bad["preview_events"][0]["tokens"][0]["horizon"] = -1
    result = ds.assemble_validation_result([bad], expected_keys=["a"], smoke_only=True)
    assert result["gates"]["preview_capture_complete"] is False


def test_smoke_signature_must_match_model_baseline_split():
    manifest = {"splits": {"dev_screen": [["test-clean", 1]]}, "seed": 7}
    sig = ds.preview_checkpoint_signature(
        manifest=manifest, model_fingerprint={"encoder": "frozen"}, baseline_sha256="base")
    smoke = ds.assemble_validation_result(
        [_validation_row("a")], expected_keys=["a"], smoke_only=True)
    smoke["run_signature"] = sig
    smoke["smoke_key"] = "a"
    assert ds.validate_smoke_artifact(smoke, sig, "a") is True
    changed = dict(sig)
    changed["baseline_sha256"] = "other"
    assert ds.validate_smoke_artifact(smoke, changed, "a") is False
    assert ds.validate_smoke_artifact(smoke, sig, "b") is False
    assert ds.validate_smoke_artifact({}, sig, "a") is False


def test_event_contract_backfills_commit_final_and_visible_snapshots():
    row = _validation_row("a")
    ds.ensure_event_contract(row)
    assert len(row["committed_events"]) == 1
    assert row["committed_events"][0]["event_type"] == "words_committed"
    assert row["committed_events"][0]["event_wall_s"] == 0.5
    assert len(row["finalized_events"]) == 1
    assert row["finalized_events"][0]["event_type"] == "segment_finalized"
    assert row["finalized_events"][0]["text"] == "A"
    preview = row["preview_events"][0]
    assert preview["committed_text"] == "A"
    assert preview["preview_text"] == "x"
    assert preview["visible_text"] == "A x"


def test_visible_revision_metric_counts_replaced_words():
    row = _validation_row("a")
    first = row["preview_events"][0]
    second = copy.deepcopy(first)
    second["revision"] = 1
    second["text"] = "y"
    second["visible_text"] = "A y"
    second["tokens"] = []
    row["preview_events"].append(second)
    ds.ensure_event_contract(row)
    metrics = ds.visible_revision_metrics([row])
    assert metrics["changed_snapshots"] == 1
    assert metrics["retracted_words"] == 1
    assert metrics["visible_word_retraction_rate"] == 0.5
