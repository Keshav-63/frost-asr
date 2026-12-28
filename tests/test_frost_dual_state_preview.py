from __future__ import annotations

import copy

import numpy as np
import pytest

from frost.stream import lookahead_preview as lp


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

    def feed(self, frames):
        self.feed_calls += 1
        self.n_frames += len(frames)
        emitted = []
        while self.next_frame < self.n_frames:
            frame = self.next_frame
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
