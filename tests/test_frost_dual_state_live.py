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


def test_ui_has_accessible_controls_and_separate_dual_state_regions():
    from html.parser import HTMLParser

    class PageParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = set()
            self.labels_for = set()
            self.buttons = []
            self._button = None

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if "id" in attrs:
                self.ids.add(attrs["id"])
            if tag == "label" and "for" in attrs:
                self.labels_for.add(attrs["for"])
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

    parser = PageParser()
    parser.feed((ROOT / "web_ui" / "dual_state_live.html").read_text(encoding="utf-8"))
    assert {"micButton", "stopButton", "fileInput", "fileButton", "demoButton",
            "committedText", "previewText", "finalText", "eventLog", "status"} <= parser.ids
    assert {"fileInput"} <= parser.labels_for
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
