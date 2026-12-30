from __future__ import annotations

import json
import sys
import time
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

    events = stream.process([_full_chunk()], event_wall_s=2.4, t_expected=14)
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
    events = stream.process([chunk], event_wall_s=1.0, t_expected=4)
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
    for name, expected_eos in (
        ("Q8H8_N8_16_P3Z", "p3z"),
        ("Q8H14_N8_16_P3Z", "p3z"),
        ("Q8A6_DEVL_utt", "always"),
    ):
        err, res = live.dual_resolve_start_request({"config": name})
        assert err is None and res["cfg"].name == name and res["final_pass"] == expected_eos
    err, _ = live.dual_resolve_start_request({"config": "unknown_mode"})
    assert err is not None
    err, _ = live.dual_resolve_start_request([])
    assert err is not None


def test_ui_has_accessible_controls_and_separate_dual_state_regions():
    from html.parser import HTMLParser

    class PageParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = set()
            self.labels_for = set()
            self.buttons = []
            self.select_options = {}
            self.selected_options = []
            self._button = None
            self._select_id = None

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if "id" in attrs:
                self.ids.add(attrs["id"])
            if tag == "label" and "for" in attrs:
                self.labels_for.add(attrs["for"])
            if tag == "select":
                self._select_id = attrs.get("id")
            if tag == "option" and self._select_id:
                self.select_options.setdefault(self._select_id, []).append(attrs.get("value"))
                if "selected" in attrs:
                    self.selected_options.append(attrs.get("value"))
            if tag == "button":
                self._button = []
            if tag in {"section", "div", "span", "output"} and attrs.get("aria-live"):
                self.ids.add(attrs.get("id"))

        def handle_data(self, data):
            if self._button is not None:
                self._button.append(data)

        def handle_endtag(self, tag):
            if tag == "button" and self._button is not None:
                self.buttons.append(" ".join("".join(self._button).split()))
                self._button = None
            if tag == "select":
                self._select_id = None

    parser = PageParser()
    parser.feed((ROOT / "web_ui" / "dual_state_live.html").read_text(encoding="utf-8"))
    assert {"micButton", "stopButton", "fileInput", "fileButton", "demoButton",
            "committedText", "previewText", "finalText", "eventLog", "status"} <= parser.ids
    assert {"fileInput", "configSelect"} <= parser.labels_for
    assert parser.select_options == {
        "configSelect": ["Q8A6_DEVL_utt", "Q8A6_dual_preview"],
    }
    assert parser.selected_options == ["Q8A6_DEVL_utt"]
    assert "Start microphone" in parser.buttons
    assert "Stop" in parser.buttons
    assert "Play audio file" in parser.buttons
    assert any("interface demo" in button.lower() for button in parser.buttons)


def test_ui_demo_is_explicitly_synthetic_and_not_an_asr_claim():
    html = (ROOT / "web_ui" / "dual_state_live.html").read_text(encoding="utf-8")
    script = (ROOT / "web_ui" / "dual_state_live.js").read_text(encoding="utf-8")
    assert "UI demo" in html and "no ASR" in html
    assert "synthetic" in script.lower()
    assert "model_clock" in script
    for unsupported in ("4.0625%", "0.313 s", "production ready", "acoustic latency"):
        assert unsupported not in html


def test_static_routes_serve_assets_and_reject_nonlocal_host():
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    live.DualHandler.page_html = (ROOT / "web_ui" / "dual_state_live.html").read_bytes()
    live.DualHandler.worklet_js = (ROOT / "web_ui" / "frost-capture.worklet.js").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", 0), live.DualHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        for path, marker in (("/", b"Dual-state live"),
                             ("/dual_state_live.css", b".transcript-card"),
                             ("/dual_state_live.js", b"FrostDualLive"),
                             ("/frost-capture.worklet.js", b"FrostCaptureProcessor")):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
            response = connection.getresponse()
            body = response.read()
            connection.close()
            assert response.status == 200, path
            assert marker in body, path

        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/favicon.ico", headers={"Host": f"127.0.0.1:{port}"})
        response = connection.getresponse()
        response.read()
        connection.close()
        assert response.status == 204

        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/dual_state_live.js", headers={"Host": "evil.example"})
        response = connection.getresponse()
        response.read()
        connection.close()
        assert response.status == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("args", (["--host", "0.0.0.0"], ["--cache-dir", "disk-cache"]))
def test_server_rejects_nonlocal_or_disk_backed_launch_before_model_loading(args, monkeypatch):
    monkeypatch.setattr(live.base, "set_high_priority", lambda _: None)
    monkeypatch.setattr(live.base, "resample_to_16k", lambda *args: None)

    def unexpected_model_load(_):
        raise AssertionError("model loading must not happen for an invalid launch")

    monkeypatch.setattr(live.se, "resolve_model_paths", unexpected_model_load)
    assert live.main(args) == 2


def test_emitted_preview_is_clamped_before_serialization():
    chunk = _full_chunk()
    chunk.frames = np.zeros((4, 1024), dtype=np.float32)
    chunk.core = chunk.T_new = chunk.emitted_after = 4
    chunk.T_total = 4
    chunk.lookahead_frames = np.zeros((0, 1024), dtype=np.float32)
    stream = DualStateEventStream(FakeTDT(next_frame=0), s3.JoinStatsRecorder(), "terminal")
    emitted = stream.process([chunk], event_wall_s=1.0, t_expected=4)
    serialized = json.loads(json.dumps(emitted))
    stream.finish(event_wall_s=1.1, t_expected=4)
    assert serialized[1]["next_core_start"] == 4
    assert serialized[1]["next_core_end"] == 4


def test_live_clock_is_read_after_stable_and_preview_decode():
    tdt = FakeTDT(next_frame=0, emit_map={8: (2, "▁preview")})
    recorder = s3.JoinStatsRecorder()
    recorder.install(tdt)
    stream = DualStateEventStream(tdt, recorder, "clock")
    times = iter((2.4, 2.5))
    events = stream.process([_full_chunk()], event_wall_s=0.0, clock=lambda: next(times))
    assert events[0]["event_wall_s"] == 2.4
    assert events[1]["event_wall_s"] == 2.5
    assert events[1]["tokens"][0]["lag_s"] == pytest.approx(2.5 - 0.72)


def test_stable_decode_time_is_tracked_for_live_compute_stats():
    stream = DualStateEventStream(FakeTDT(next_frame=0), s3.JoinStatsRecorder(), "stats")
    chunk = _full_chunk()
    stream.process([chunk], event_wall_s=1.0)
    assert stream.stable_decode_s > 0.0
    assert chunk.dec_s >= stream.stable_decode_s


def test_mobile_controls_preserve_zoom_and_gate_hover_to_capable_pointers():
    html = (ROOT / "web_ui" / "dual_state_live.html").read_text(encoding="utf-8")
    css = (ROOT / "web_ui" / "dual_state_live.css").read_text(encoding="utf-8")
    assert "viewport-fit=cover" in html
    assert "user-scalable=no" not in html and "maximum-scale=1" not in html
    assert 'name="theme-color"' in html
    assert "@media (hover: hover) and (pointer: fine)" in css
    assert "@media (pointer: coarse)" in css
    coarse = css.split("@media (pointer: coarse)", 1)[1]
    assert "font-size: 16px" in coarse


def _clear_recent():
    if hasattr(live, "RECENT_SESSIONS"):
        live.RECENT_SESSIONS.clear()


def _drain_events(session):
    events = []
    while True:
        event, closed = session.events.get(timeout=0)
        if event is None:
            assert closed
            return events
        events.append(event)


def test_worker_lifecycle_pcm_provenance_stats_and_active_release(monkeypatch):
    class FakeEncoder:
        def __init__(self):
            self.graph_opts = []
            self.T_expected = 15
            self.n_mel = 0
            self.feed_calls = 0

        def feed_mel(self, normalized):
            self.n_mel += normalized.shape[1]
            self.feed_calls += 1
            return [_full_chunk()] if self.feed_calls == 1 else []

        def finish(self):
            self.T_expected = 16
            tail = _full_chunk()
            tail.chunk = 1
            tail.core = tail.T_new = 8
            tail.emitted_before = 8
            tail.emitted_after = 16
            tail.T_total = 16
            tail.lookahead_frames = np.zeros((0, 1024), dtype=np.float32)
            tail.full_frames = np.zeros((8, 1024), dtype=np.float32)
            return [tail]

    class FakeMel:
        def __init__(self):
            self.input_lengths = []

        def process(self, samples):
            self.input_lengths.append(len(samples))
            return np.zeros((128, max(1, len(samples) // 160)), dtype=np.float32)

        def flush(self):
            return np.zeros((128, 0), dtype=np.float32)

    class FakeNormalizer:
        def set_encoder_geometry(self, q, a):
            assert (q, a) == (8, 6)

        def update(self, raw):
            return raw

        def flush(self):
            return np.zeros((128, 0), dtype=np.float32)

    encoder = FakeEncoder()
    mel = FakeMel()
    tdt = FakeTDT(next_frame=0, emit_map={8: (2, "▁preview")})
    monkeypatch.setattr(live.e1a, "LookaheadEncoder", lambda *args, **kwargs: encoder)
    monkeypatch.setattr(live.se, "IncrementalTDT", lambda *args, **kwargs: tdt)
    monkeypatch.setattr(live.se, "StreamingLogMel", lambda: mel)
    monkeypatch.setattr(live.se, "RunningNormalizer", FakeNormalizer)
    monkeypatch.setitem(live.base.ENGINE, "enc_sess", object())
    monkeypatch.setitem(live.base.ENGINE, "tdt", object())
    live.base.ACTIVE["sess"] = None
    _clear_recent()
    session = live.DualLiveSession("worker-life", live.dual_resolve_start_request({})[1]["cfg"], "running")
    live.base.ACTIVE["sess"] = session
    session.start()
    session.push_audio(b"\x01\x00\x02", 16000)
    session.push_audio(b"", 16000)
    session.push_audio(np.zeros(480, dtype=np.int16).tobytes(), 48000)
    session.request_stop()
    session.thread.join(timeout=10)
    assert not session.thread.is_alive()
    events = _drain_events(session)
    kinds = [event["event_type"] for event in events]
    assert kinds == ["started", "words_committed", "preview_updated", "words_committed",
                     "preview_updated", "segment_finalized", "done"]
    previews = [event for event in events if event["event_type"] == "preview_updated"]
    assert previews[0]["next_core_start"] == 8
    assert previews[0]["next_core_end"] == 16
    assert previews[1]["next_core_start"] == previews[1]["next_core_end"] == 16
    assert mel.input_lengths == [1, 160]
    final = events[-2]
    assert final["text"] == "core preview"
    assert final["stats"]["chunks"] == 2
    assert final["stats"]["dec_s"] > 0
    assert live.base.ACTIVE["sess"] is None
    _clear_recent()


def test_fast_worker_failure_can_be_replayed_over_sse_after_active_drop(monkeypatch):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    monkeypatch.setattr(live.e1a, "LookaheadEncoder",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("init boom")))
    monkeypatch.setitem(live.base.ENGINE, "enc_sess", object())
    live.base.ACTIVE["sess"] = None
    _clear_recent()
    session = live.DualLiveSession("fast-fail", live.dual_resolve_start_request({})[1]["cfg"], "running")
    live.base.ACTIVE["sess"] = session
    session.start()
    session.thread.join(timeout=10)
    assert not session.thread.is_alive()
    assert live.base.ACTIVE["sess"] is None

    server = ThreadingHTTPServer(("127.0.0.1", 0), live.DualHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", "/api/events?sid=fast-fail")
        response = connection.getresponse()
        body = response.read().decode("utf-8")
        connection.close()
        assert response.status == 200
        assert "init boom" in body
        assert '"event_type": "error"' in body
        assert '"event_type": "done"' in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        _clear_recent()


def test_sse_broken_pipe_stops_active_session_after_reconnect_grace(monkeypatch):
    class BrokenWriter:
        def write(self, _):
            raise BrokenPipeError("client vanished")

        def flush(self):
            pass

    session = live.DualLiveSession("disconnect", live.dual_resolve_start_request({})[1]["cfg"], "running")
    live.base.ACTIVE["sess"] = session
    monkeypatch.setattr(live, "SSE_RECONNECT_GRACE_S", 0.01, raising=False)
    handler = object.__new__(live.DualHandler)
    handler.wfile = BrokenWriter()
    session.events.put({"event_type": "probe"})
    handler._stream_events(session)
    deadline = time.monotonic() + 2
    while not session.stop_sent and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.stop_sent
    assert session.audio_q.get_nowait() is None
    live.base.ACTIVE["sess"] = None


def test_browser_async_error_recovery_contract():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the browser async contract harness")
    result = subprocess.run(
        [node, "--test", str(ROOT / "tests" / "dual_state_live_error_harness.mjs")],
        cwd=ROOT, capture_output=True, text=True, timeout=45, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_idle_sweeper_requests_stop(monkeypatch):
    class StopEvent:
        def __init__(self):
            self.calls = 0

        def wait(self, _):
            self.calls += 1
            return self.calls > 1

    session = live.DualLiveSession("idle", live.dual_resolve_start_request({})[1]["cfg"], "running")
    session.last_activity = 0
    monkeypatch.setattr(live.base, "_get_active", lambda: session)
    monkeypatch.setattr(live.base, "IDLE_TTL_S", 0)
    live.base.sweeper(StopEvent())
    assert session.stop_sent
    assert session.audio_q.get_nowait() is None
