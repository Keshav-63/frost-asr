"""Raw log-mel on a global frame grid (numpy, no torch).

Framing matches frost.nemo_conformer.mel_frontend (torch.stft, center=True,
n_fft=512, hop=160, win=400, log(mel+1e-5)) so whole-file outputs are
comparable, but computed from explicit global frame indices: frame f covers
samples [160f-200, 160f+200) of the original signal (reflect-padded at
stream edges). `logmel_slice` computes only frames [f0,f1) from a waveform
buffer whose sample 0 is global sample `buffer_start`; results must equal
the corresponding slice of `logmel_full` (unit-tested) — this is what makes
windowed decoding stitch on frames, never text (spec §4.1/§4.2).
"""

from __future__ import annotations

import numpy as np

HOP = 160
WIN = 400
N_FFT = 512
PAD = N_FFT // 2  # 256, torch.stft center=True pad


def _fb2d(fb) -> np.ndarray:
    a = np.asarray(fb, dtype=np.float64)
    if a.ndim == 3:
        a = a[0]
    assert a.shape == (80, 257), f"fb shape {a.shape}, expected (80,257)"
    return a


def _frames(wave: np.ndarray, fb: np.ndarray, window: np.ndarray,
            f0: int, f1: int, buffer_start: int) -> np.ndarray:
    """Log-mel frames [f0,f1) (global indices). Wave sample 0 ≡ global
    buffer_start. Caller must provide context samples for the requested
    frames (reflect pad is applied only at true stream edges, i.e. when
    buffer_start==0 for f0==0 side / end of wave for the far side)."""
    wave = np.asarray(wave, dtype=np.float64).ravel()
    n_out = max(0, f1 - f0)
    if n_out == 0:
        return np.zeros((80, 0))
    # global sample span needed: [160*f0-200, 160*f1+200) in global coords
    need_lo = HOP * f0 - WIN // 2 - buffer_start
    need_hi = HOP * f1 + WIN // 2 - buffer_start
    seg = wave[max(0, need_lo):need_hi]
    # Pad both sides to exact coverage [need_lo, need_hi): reflect at true
    # stream edges (buffer_start==0 on the left; wave end == stream end on
    # the right is indistinguishable here and reflect is torch's centre-pad
    # mode), edge otherwise (missing retained context — those frames sit in
    # the fuser drop zone, so values don't affect commits).
    left_missing = max(0, -need_lo)
    target_len = need_hi - need_lo
    right_missing = max(0, target_len - left_missing - len(seg))
    if left_missing or right_missing:
        mode = "reflect" if (buffer_start == 0 and len(seg) > 1) else "edge"
        seg = np.pad(seg, (left_missing, right_missing), mode=mode)
    # seg is constructed to start exactly at frame f0's window start
    # (padding compensates the clipped context), so frames are hop-spaced.
    starts = HOP * np.arange(n_out)
    idx = starts[:, None] + np.arange(WIN)[None, :]
    frames = seg[idx] * np.asarray(window, dtype=np.float64)[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    mag2 = spec.real ** 2 + spec.imag ** 2  # [T,257]
    mel = mag2 @ fb.T  # [T,80]
    return np.log(mel + 1e-5).T  # [80,T]


def logmel_full(wave, fb, window) -> np.ndarray:
    """Raw log-mel [80,T] for a whole signal (global frame 0 = stream start)."""
    wave = np.asarray(wave, dtype=np.float64).ravel()
    T = 1 + len(wave) // HOP
    return _frames(wave, _fb2d(fb), np.asarray(window, dtype=np.float64), 0, T, 0)


def logmel_slice(wave, buffer_start: int, fb, window, f0: int, f1: int) -> np.ndarray:
    """Raw log-mel global frames [f0,f1) from a buffer starting at global
    sample `buffer_start`. Equals logmel_full(...)[:,f0:f1] when the buffer
    covers frames' context (session ring buffer guarantees this for the
    retained window; stream edges handled by reflect pad when
    buffer_start==0)."""
    return _frames(np.asarray(wave, dtype=np.float64).ravel(), _fb2d(fb),
                   np.asarray(window, dtype=np.float64), f0, f1, int(buffer_start))


def mel_frame_count(n_samples: int) -> int:
    return 1 + n_samples // HOP
