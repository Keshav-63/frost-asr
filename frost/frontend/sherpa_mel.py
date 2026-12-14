"""Sherpa-exact NeMo log-mel frontend (numpy).

Replicates sherpa-onnx's offline NeMo-CTC feature pipeline, verified against
upstream sources (kaldi-native-fbank OnlineNemoFbank, sherpa-onnx
offline-stream NemoNormalizePerFeature, math.cc):

  1. pre-emphasis 0.97 on the whole signal (sample 0 unchanged; uses
     original previous samples, i.e. descending loop in knf)
  2. STFT center=True (const pad n_fft//2), Hann window of length 400
     centered in the 512 FFT frame, hop 160 -> power spectrum
  3. librosa/Slaney mel filterbank (80 bins, fmin=0, fmax=8000, slaney norm)
  4. log(mel + 2^-24)
  5. per-feature normalization over time: (x-mean)/(sqrt(var)+1e-5)

The previous torch frontend (frost.nemo_conformer.mel_frontend) lacked
pre-emphasis, used log guard 1e-5 and unbiased std with no eps — the
measured parity tax vs sherpa was 95.6% token match / +1.98 WER pts
(results/en_greedy_parity.json). Variants (fb source, variance estimator,
window periodicity, pre-emphasis on/off) are exposed for the parity grid
(experiments/sherpa_frontend_parity.py); defaults are the sherpa-exact
configuration as of sherpa-onnx master / kaldi-native-fbank master.
"""
from __future__ import annotations

import numpy as np

SR = 16000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 80
LOG_GUARD = 2.0 ** -24  # knf kLogGuard = 0x1p-24


def hz_to_mel_slaney(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    out = np.where(f <= 1000.0, f * 3.0 / 200.0,
                   15.0 + 14.545078505785561 * np.log(np.maximum(f, 1e-12) / 1000.0))
    return out


def mel_to_hz_slaney(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    return np.where(m <= 15.0, 200.0 / 3.0 * m,
                    1000.0 * np.exp((m - 15.0) * 0.06875177742094911))


def librosa_fb(n_mels: int = N_MELS, n_fft: int = N_FFT, sr: int = SR,
               fmin: float = 0.0, fmax: float = 8000.0) -> np.ndarray:
    """knf InitLibrosaMelBanks equivalent: triangular, slaney norm, peak
    weight 2/(right-left), zero outside (left,right) open interval."""
    mel_lo = float(hz_to_mel_slaney(np.array([fmin]))[0])
    mel_hi = float(hz_to_mel_slaney(np.array([fmax]))[0])
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts = mel_to_hz_slaney(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        w = np.zeros_like(fft_freqs)
        inside = (fft_freqs > left) & (fft_freqs < right)
        lo_side = fft_freqs <= center
        w[inside & lo_side] = (fft_freqs[inside & lo_side] - left) / (center - left)
        w[inside & ~lo_side] = (right - fft_freqs[inside & ~lo_side]) / (right - center)
        w *= 2.0 / (right - left)
        fb[m] = w
    return fb.astype(np.float32)


def _hann512(win: int = WIN, n_fft: int = N_FFT, periodic: bool = False) -> np.ndarray:
    n = np.arange(win, dtype=np.float64)
    denom = win if periodic else (win - 1)
    w400 = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / denom)
    w = np.zeros(n_fft, dtype=np.float64)
    pad = (n_fft - win) // 2
    w[pad:pad + win] = w400
    return w


def sherpa_logmel(wave: np.ndarray, *, fb: np.ndarray | None = None,
                  preemph: float = 0.97, periodic: bool = False,
                  log_guard: float = LOG_GUARD,
                  normalize: str = "per_feature_pop") -> np.ndarray:
    """wave: (T,) float32 in [-1,1] -> (80, Tmel) float32 log-mel."""
    x = np.asarray(wave, dtype=np.float64).ravel().copy()
    if preemph and len(x) > 1:
        x[1:] -= preemph * x[:-1]  # RHS temp => original prev samples (knf descending)
    padded = np.pad(x, (N_FFT // 2, N_FFT // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    win512 = _hann512(periodic=periodic)
    spec = np.fft.rfft(frames * win512[None, :], n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).T  # (257, T)
    if fb is None:
        fb = librosa_fb()
    mel = np.asarray(fb, dtype=np.float64) @ power
    logmel = np.log(mel + log_guard)
    if normalize == "per_feature_pop":
        mean = logmel.mean(axis=1, keepdims=True)
        var = logmel.var(axis=1, keepdims=True)  # population (ddof=0)
        logmel = (logmel - mean) / (np.sqrt(var) + 1e-5)
    elif normalize == "per_feature_sample":
        mean = logmel.mean(axis=1, keepdims=True)
        var = logmel.var(axis=1, keepdims=True, ddof=1) if logmel.shape[1] > 1 \
            else logmel.var(axis=1, keepdims=True)
        logmel = (logmel - mean) / (np.sqrt(var) + 1e-5)
    elif normalize != "none":
        raise ValueError(normalize)
    return logmel.astype(np.float32)
