"""Stateful band-limited resampling and correlation-aware stereo downmix."""
from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np

TARGET_SR = 16000


def downmix_stereo_safe(samples: np.ndarray, *, channels_first: bool = False,
                        silent_ratio: float = 1e-3,
                        corr_threshold: float = -0.2) -> tuple[np.ndarray, dict]:
    """Convert mono or multi-channel audio to mono without silent drops or phase cancellation.

    Rules for stereo (2 channels):
    - If one channel is near-silent relative to the other (rms < silent_ratio * max_rms),
      select the active channel directly (preserves full 0 dB speech energy instead of -6 dB).
    - If both channels are active and anti-phase (Pearson corr <= corr_threshold),
      select the max-RMS channel and record a warning.
    - Otherwise average the two channels.

    For >2 channels, drop near-silent channels, fall back to max-RMS if averaging
    would lose >3 dB relative to the loudest channel, else average active channels.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32), {"channels": 0, "mode": "empty", "warning": None}
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32), {
            "channels": 1, "mode": "mono_passthrough", "warning": None,
        }
    if arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D audio array, got shape {arr.shape}")
    ch_arr = arr if channels_first else arr.T  # [C, N]
    n_ch, n_samp = ch_arr.shape
    if n_ch == 1:
        return np.ascontiguousarray(ch_arr[0], dtype=np.float32), {
            "channels": 1, "mode": "mono_passthrough", "warning": None,
        }
    rms = np.sqrt(np.mean(ch_arr.astype(np.float64) ** 2, axis=1))
    max_rms = float(np.max(rms))
    if max_rms <= 0.0:
        return np.zeros((n_samp,), dtype=np.float32), {
            "channels": n_ch, "mode": "silence", "warning": None,
        }
    best_ch = int(np.argmax(rms))
    if n_ch == 2:
        min_rms = float(np.min(rms))
        if min_rms < silent_ratio * max_rms:
            return np.ascontiguousarray(ch_arr[best_ch], dtype=np.float32), {
                "channels": 2, "mode": f"active_channel_{best_ch}",
                "rms": [float(rms[0]), float(rms[1])], "corr": None,
                "warning": f"stereo channel {1 - best_ch} near-silent; kept channel {best_ch}",
            }
        denom = float(rms[0] * rms[1]) * float(n_samp)
        corr = float(np.dot(ch_arr[0].astype(np.float64), ch_arr[1].astype(np.float64)) / denom) if denom > 0 else 0.0
        if corr <= corr_threshold:
            return np.ascontiguousarray(ch_arr[best_ch], dtype=np.float32), {
                "channels": 2, "mode": f"anti_phase_channel_{best_ch}",
                "rms": [float(rms[0]), float(rms[1])], "corr": corr,
                "warning": f"stereo anti-phase detected (corr={corr:.3f}); kept channel {best_ch}",
            }
        mixed = 0.5 * (ch_arr[0] + ch_arr[1])
        return np.ascontiguousarray(mixed, dtype=np.float32), {
            "channels": 2, "mode": "stereo_mean",
            "rms": [float(rms[0]), float(rms[1])], "corr": corr, "warning": None,
        }

    active = [i for i in range(n_ch) if float(rms[i]) >= silent_ratio * max_rms]
    if len(active) == 1:
        idx = active[0]
        return np.ascontiguousarray(ch_arr[idx], dtype=np.float32), {
            "channels": n_ch, "mode": f"active_channel_{idx}",
            "rms": [float(x) for x in rms], "warning": f"kept sole active channel {idx}",
        }
    mixed = np.mean(ch_arr[active], axis=0).astype(np.float32)
    mix_rms = float(np.sqrt(np.mean(mixed.astype(np.float64) ** 2)))
    if mix_rms < 0.707 * max_rms:
        return np.ascontiguousarray(ch_arr[best_ch], dtype=np.float32), {
            "channels": n_ch, "mode": f"phase_safe_channel_{best_ch}",
            "rms": [float(x) for x in rms],
            "warning": f"multi-channel phase cancellation risk; kept channel {best_ch}",
        }
    return np.ascontiguousarray(mixed, dtype=np.float32), {
        "channels": n_ch, "mode": "active_mean", "rms": [float(x) for x in rms], "warning": None,
    }


def _try_import_soxr():
    try:
        import soxr  # type: ignore

        return soxr
    except Exception:  # noqa: BLE001
        return None


def _try_import_resample_poly():
    try:
        from scipy.signal import resample_poly

        return resample_poly
    except Exception:  # noqa: BLE001
        return None


def resample_offline_16k(x: np.ndarray, sr_in: int, *, target_sr: int = TARGET_SR,
                         quality: str = "HQ") -> np.ndarray:
    """High-quality offline resampling to 16 kHz. Fails loudly if no band-limited backend exists."""
    sr = int(sr_in)
    tgt = int(target_sr)
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    if sr <= 0 or tgt <= 0:
        raise ValueError(f"invalid sample rates sr_in={sr}, target_sr={tgt}")
    if arr.size == 0 or sr == tgt:
        return arr
    soxr = _try_import_soxr()
    if soxr is not None:
        return np.ascontiguousarray(soxr.resample(arr, sr, tgt, quality=quality), dtype=np.float32)
    resample_poly = _try_import_resample_poly()
    if resample_poly is not None:
        warnings.warn(
            "soxr unavailable; falling back to scipy.signal.resample_poly (band-limited)",
            RuntimeWarning, stacklevel=2)
        g = math.gcd(sr, tgt)
        return np.ascontiguousarray(resample_poly(arr, tgt // g, sr // g), dtype=np.float32)
    raise RuntimeError(
        "No band-limited resampler available (install 'soxr' or 'scipy'); "
        "silent linear interpolation is disabled")


class StreamingResampler16k:
    """Stateful per-session streaming resampler to 16 kHz mono float32.

    Uses ``soxr.ResampleStream`` (HQ polyphase/FFT FIR state preserved across chunks).
    Falls back with a RuntimeWarning to a scipy overlap-save ``resample_poly`` buffer
    if ``soxr`` is missing; raises ``RuntimeError`` if neither backend is installed.
    """

    def __init__(self, sr_in: int, *, target_sr: int = TARGET_SR,
                 quality: str = "HQ", backend: Optional[str] = None):
        sr = int(sr_in)
        tgt = int(target_sr)
        if sr <= 0 or tgt <= 0:
            raise ValueError(f"invalid sample rates sr_in={sr}, target_sr={tgt}")
        self.sr_in = sr
        self.target_sr = tgt
        self.input_samples = 0
        self.output_samples = 0
        self.warnings: list[str] = []
        self._flushed = False
        self._soxr_stream = None
        self._resample_poly = None
        self._up = 1
        self._down = 1
        self._history = np.zeros((0,), dtype=np.float32)
        self._pending = np.zeros((0,), dtype=np.float32)
        self._pad_in = 0
        self._emitted_before_cur = 0
        self._scipy_out_pos = 0
        self._all_chunks_tail_ctx = np.zeros((0,), dtype=np.float32)

        if sr == tgt:
            self.backend = "passthrough"
            return

        use_soxr = backend in (None, "soxr")
        soxr = _try_import_soxr() if use_soxr else None
        if soxr is not None:
            self._soxr_stream = soxr.ResampleStream(
                sr, tgt, num_channels=1, dtype="float32", quality=quality)
            self.backend = f"soxr:{quality}"
            return

        if backend == "soxr":
            raise RuntimeError("requested soxr backend is not installed")

        resample_poly = _try_import_resample_poly()
        if resample_poly is None:
            raise RuntimeError(
                "No band-limited streaming resampler available (install 'soxr' or 'scipy'); "
                "silent linear interpolation is disabled")
        msg = "soxr unavailable; using scipy overlap-save streaming resample_poly"
        self.warnings.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        self._resample_poly = resample_poly
        g = math.gcd(sr, tgt)
        self._up = tgt // g
        self._down = sr // g
        # Half-length of scipy's default Kaiser FIR filter (half_len = 10 * max(up, down))
        # plus small margin so edge transients never leak into committed output.
        self._pad_in = max(32, int(math.ceil(16.0 * max(self._up, self._down) / self._up)))
        # Keep the raw input buffer only up to the overlap needed (bounded memory).
        self._history = np.zeros((0,), dtype=np.float32)
        self._pending = np.zeros((0,), dtype=np.float32)
        self._scipy_consumed_in = 0
        self._scipy_emitted_out = 0
        self.backend = "scipy_overlap_save"

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if self._flushed:
            raise RuntimeError("StreamingResampler16k is already flushed")
        arr = np.ascontiguousarray(np.asarray(chunk, dtype=np.float32)).reshape(-1)
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)
        self.input_samples += int(arr.size)
        if self.backend == "passthrough":
            self.output_samples += int(arr.size)
            return arr
        if self._soxr_stream is not None:
            out = np.ascontiguousarray(self._soxr_stream.resample_chunk(arr, last=False), dtype=np.float32)
            self.output_samples += int(out.size)
            return out
        return self._scipy_process(arr, final=False)

    def _scipy_process(self, arr: np.ndarray, *, final: bool) -> np.ndarray:
        # Maintain [left_pad | pending] so we only emit samples strictly away from the right edge.
        if arr.size:
            self._pending = np.concatenate((self._pending, arr))
        if self._pending.size == 0:
            return np.zeros((0,), dtype=np.float32)
        # Keep alignment on exact multiples of self._down so output indexing is phase-exact.
        pad = self._pad_in
        left_len = self._history.size
        if not final:
            usable_end = (self._pending.size - pad) // self._down * self._down
            if usable_end <= 0:
                return np.zeros((0,), dtype=np.float32)
            # Align left history length to a multiple of self._down as well.
            left_aligned = (left_len // self._down) * self._down
            left = self._history[left_len - left_aligned:]
            right_len = min(self._pending.size - usable_end, pad)
            window = np.concatenate((left, self._pending[:usable_end + right_len]))
            y = self._resample_poly(window, self._up, self._down).astype(np.float32, copy=False)
            out_start = (left_aligned // self._down) * self._up
            out_end = ((left_aligned + usable_end) // self._down) * self._up
            out = np.ascontiguousarray(y[out_start:out_end], dtype=np.float32)
            consumed = self._pending[:usable_end]
            combined = np.concatenate((self._history, consumed))
            keep_hist = ((pad + self._down - 1) // self._down) * self._down
            self._history = np.ascontiguousarray(combined[-keep_hist:], dtype=np.float32)
            self._pending = np.ascontiguousarray(self._pending[usable_end:], dtype=np.float32)
            self.output_samples += int(out.size)
            return out
        left_aligned = (left_len // self._down) * self._down
        left = self._history[left_len - left_aligned:]
        window = np.concatenate((left, self._pending))
        y = self._resample_poly(window, self._up, self._down).astype(np.float32, copy=False)
        out_start = (left_aligned // self._down) * self._up
        out = np.ascontiguousarray(y[out_start:], dtype=np.float32)
        self._history = np.zeros((0,), dtype=np.float32)
        self._pending = np.zeros((0,), dtype=np.float32)
        self.output_samples += int(out.size)
        return out

    def flush(self) -> np.ndarray:
        if self._flushed:
            return np.zeros((0,), dtype=np.float32)
        self._flushed = True
        if self.backend == "passthrough":
            return np.zeros((0,), dtype=np.float32)
        if self._soxr_stream is not None:
            out = np.ascontiguousarray(
                self._soxr_stream.resample_chunk(np.zeros((0,), dtype=np.float32), last=True),
                dtype=np.float32)
            self.output_samples += int(out.size)
            return out
        return self._scipy_process(np.zeros((0,), dtype=np.float32), final=True)

    def stats(self) -> dict:
        return {
            "backend": self.backend,
            "sr_in": self.sr_in,
            "target_sr": self.target_sr,
            "input_samples": self.input_samples,
            "output_samples": self.output_samples,
            "warnings": list(self.warnings),
        }
