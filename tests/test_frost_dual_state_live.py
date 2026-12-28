from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import frost_dual_state_live_server as live  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost.stream.dual_state_live import DualStateEventStream  # noqa: E402
from test_frost_dual_state_preview import FakeTDT, _full_chunk  # noqa: E402


def test_event_stream_orders_commit_preview_and_final_without_contamination():
    tdt = FakeTDT(next_frame=0, emit_map={8: (2, "▁preview")})
    tdt.joins = 0
    recorder = s3.JoinStatsRecorder()
    recorder.install(tdt)
    stream = DualStateEventStream(tdt, recorder, "test-clean:0")

    events = stream.process([_full_chunk()], event_wall_s=2.4)
    assert [event["event_type"] for event in events] == ["words_committed", "preview_updated"]
    preview = events[1]
    assert preview["tokens"][0]["frame"] == 8
    assert (preview["tokens"][0]["local_j"], preview["tokens"][0]["horizon"]) == (0, 5)
    assert preview["visible_text"] == "core preview"
    assert tdt.text == "core"
    assert recorder.n_joins == tdt.joins

    final = stream.finish(event_wall_s=3.0, t_expected=14)
    assert final[0]["event_type"] == "segment_finalized"
    assert final[0]["text"] == "core"
    assert preview["next_core_end"] == 14
    with pytest.raises(RuntimeError, match="finished"):
        stream.process([_full_chunk()], event_wall_s=3.1)
    json.dumps(stream.events)


def test_empty_lookahead_has_empty_preview_and_real_terminal_span():
    chunk = _full_chunk()
    chunk.frames = np.zeros((4, 1024), dtype=np.float32)
    chunk.core = chunk.T_new = chunk.emitted_after = 4
    chunk.T_total = 4
    chunk.lookahead_frames = np.zeros((0, 1024), dtype=np.float32)
    stream = DualStateEventStream(FakeTDT(next_frame=0), s3.JoinStatsRecorder(), "x")
    events = stream.process([chunk], event_wall_s=1.0)
    assert events[1]["text"] == "" and events[1]["tokens"] == []
    stream.finish(event_wall_s=1.1, t_expected=4)
    assert events[1]["next_core_start"] == events[1]["next_core_end"] == 4


def test_pcm_decode_drops_odd_byte_and_resamples():
    odd = live.pcm_to_float32(b"\x01\x00\x02", 16000)
    assert odd.shape == (1,) and odd.dtype == np.float32
    assert live.pcm_to_float32(b"", 16000).shape == (0,)
    converted = live.pcm_to_float32(np.zeros(480, dtype=np.int16).tobytes(), 48000)
    assert converted.shape == (160,)


def test_start_request_is_fixed_q8a6_and_validates_json_shape():
    err, resolved = live.dual_resolve_start_request({})
    assert err is None
    assert resolved["cfg"].name == "Q8A6_dual_preview"
    assert resolved["normalizer"] == "running"
    assert resolved["final_pass"] == "off"
    assert resolved["provisional"]["enabled"] is True
    err, _ = live.dual_resolve_start_request([])
    assert err is not None
