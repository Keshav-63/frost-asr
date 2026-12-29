from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import audio_ingest as ai  # noqa: E402
from scripts import mic_client  # noqa: E402


def _rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(r, 1e-12))


def _tone(freq_hz: float, sr: int, dur_s: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(sr * dur_s)), dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


@pytest.mark.parametrize("backend", ("soxr", "scipy"))
@pytest.mark.parametrize("sr_in", (48000, 44100))
def test_alias_suppression_exceeds_60db(backend: str, sr_in: int):
    ref_in = _tone(1000.0, sr_in, 1.0)
    alias_in = _tone(12000.0, sr_in, 1.0)
    chunk_n = int(round(sr_in * 0.064))

    def stream_run(sig: np.ndarray) -> np.ndarray:
        rs = ai.StreamingResampler16k(sr_in, backend=backend)
        parts = [rs.process(sig[i:i + chunk_n]) for i in range(0, len(sig), chunk_n)]
        parts.append(rs.flush())
        return np.concatenate(parts)

    ref_out = stream_run(ref_in)
    alias_out = stream_run(alias_in)
    # Trim edges slightly so we measure steady-state stopband attenuation.
    margin = 400
    suppression_db = _rms_db(ref_out[margin:-margin]) - _rms_db(alias_out[margin:-margin])
    assert suppression_db > 60.0, f"{backend} {sr_in}->{ai.TARGET_SR}: {suppression_db:.1f} dB"


@pytest.mark.parametrize("backend", ("soxr", "scipy"))
@pytest.mark.parametrize("sr_in", (48000, 44100))
def test_chunk_boundary_continuity_and_sample_count(backend: str, sr_in: int):
    sig = _tone(1000.0, sr_in, 1.28)
    chunk_n = int(round(sr_in * 0.064))
    rs = ai.StreamingResampler16k(sr_in, backend=backend)
    parts = [rs.process(sig[i:i + chunk_n]) for i in range(0, len(sig), chunk_n)]
    parts.append(rs.flush())
    streamed = np.concatenate(parts)
    expected = int(round(len(sig) * 16000 / sr_in))
    assert abs(len(streamed) - expected) <= 2

    # Second difference of a pure 1 kHz sine at 16 kHz is tiny and smooth everywhere.
    interior = streamed[600:-600]
    offline = ai.resample_offline_16k(sig, sr_in)
    offline_interior = offline[600:-600]
    max_d2_stream = float(np.max(np.abs(np.diff(interior, n=2))))
    max_d2_off = float(np.max(np.abs(np.diff(offline_interior, n=2))))
    assert max_d2_stream <= max_d2_off + 0.01

    # Confirm stateless per-chunk resample_poly actually produces much larger edge error.
    from scipy.signal import resample_poly

    g = math.gcd(sr_in, 16000)
    naive = np.concatenate([
        resample_poly(sig[i:i + chunk_n], 16000 // g, sr_in // g)
        for i in range(0, len(sig), chunk_n)
    ])
    naive_d2 = float(np.max(np.abs(np.diff(naive[600:-600], n=2))))
    assert max_d2_stream < naive_d2


def test_stereo_downmix_preserves_l_r_antiphase_within_0_1_db():
    speech = _tone(440.0, 16000, 0.5, amp=0.4)
    zeros = np.zeros_like(speech)
    ref_db = _rms_db(speech)

    for label, stereo, expect_warn in (
        ("L-only", np.stack([speech, zeros], axis=1), True),
        ("R-only", np.stack([zeros, speech], axis=1), True),
        ("anti-phase", np.stack([speech, -speech], axis=1), True),
        ("identical", np.stack([speech, speech], axis=1), False),
    ):
        mono, info = ai.downmix_stereo_safe(stereo)
        assert mono.shape == speech.shape
        delta_db = abs(_rms_db(mono) - ref_db)
        assert delta_db <= 0.1, f"{label}: energy delta {delta_db:.3f} dB"
        assert bool(info["warning"]) is expect_warn, (label, info)


def test_resampler_fails_loudly_without_soxr_or_scipy(monkeypatch):
    monkeypatch.setattr(ai, "_try_import_soxr", lambda: None)
    monkeypatch.setattr(ai, "_try_import_resample_poly", lambda: None)
    with pytest.raises(RuntimeError, match="silent linear interpolation is disabled"):
        ai.resample_offline_16k(_tone(440.0, 48000, 0.1), 48000)
    with pytest.raises(RuntimeError, match="silent linear interpolation is disabled"):
        ai.StreamingResampler16k(48000)
    with pytest.raises(RuntimeError, match="silent linear interpolation is disabled"):
        mic_client._resample_to_16k(_tone(440.0, 48000, 0.1), 48000)
