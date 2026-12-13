"""Logit fusion across overlapping windows (spec §4.3).

F0: newest window's centre frames win (edge frames dropped) — v1 ctxwin logic.
F1: weighted mean of probabilities (NEGATIVE CONTROL — naive CTC posterior
    averaging is documented to fail from spike-timing jitter).
F3/SAPF is the V3 I2 experiment (P8), not here.
Edge weights from the measured edge profile (results/edge_profile.json):
agreement vs whole-file rises 0.50-0.61 at the edge to ~0.88 plateau at
>=24 frames (1.9 s at 80 ms/frame). Ramp: 0 below D frames from an edge,
linear to 1 at >= F frames. Defaults D=16, F=32 (tune on dev, spec §7).
"""

from __future__ import annotations

import numpy as np

NEG_LOGP = -20.0


def edge_weight(dist: int, drop_frames: int, full_frames: int) -> float:
    if dist < drop_frames:
        return 0.0
    if dist >= full_frames:
        return 1.0
    return (dist - drop_frames) / max(1, full_frames - drop_frames)


class LogitFuser:
    def __init__(self, blank_id: int, vocab_size: int, method: str = "F0",
                 drop_frames: int = 16, full_frames: int = 32):
        self.blank = blank_id
        self.vocab = vocab_size
        self.method = method
        self.drop = drop_frames
        self.full = full_frames
        self._rows: dict[int, np.ndarray] = {}   # F0: logp rows; F1: prob sums
        self._wsum: dict[int, float] = {}        # F1 only

    def add_window(self, logp_local: np.ndarray, start_frame: int,
                   final_partial: bool = False) -> None:
        T = logp_local.shape[0]
        for local in range(T):
            g = start_frame + local
            d_right = 10 ** 9 if final_partial else (T - 1 - local)
            d_left = 10 ** 9 if start_frame == 0 else local  # stream start is a true edge
            d = min(d_left, d_right)
            w = edge_weight(d, self.drop, self.full)
            if w <= 0.0:
                continue
            if self.method == "F0":
                if w >= 1.0 or g not in self._rows:
                    self._rows[g] = logp_local[local].astype(np.float64)
            elif self.method == "F1":
                p = np.exp(logp_local[local].astype(np.float64))
                if g in self._rows:
                    self._rows[g] += w * p
                    self._wsum[g] += w
                else:
                    self._rows[g] = w * p
                    self._wsum[g] = w
            else:
                raise ValueError(f"unknown fusion method {self.method!r} (F0/F1; F3 is P8)")

    def covered_range(self) -> tuple[int, int] | None:
        if not self._rows:
            return None
        return min(self._rows), max(self._rows) + 1

    def assemble(self, lo: int, hi: int) -> np.ndarray:
        """Fused logp [hi-lo, V]. Missing frames -> blank-dominant."""
        out = np.full((max(0, hi - lo), self.vocab), NEG_LOGP, dtype=np.float64)
        if hi > lo:
            out[:, self.blank] = 0.0
        for g in range(lo, hi):
            if g not in self._rows:
                continue
            if self.method == "F1":
                p = self._rows[g] / max(self._wsum[g], 1e-9)
                out[g - lo] = np.log(np.maximum(p, 1e-12))
            else:
                out[g - lo] = self._rows[g]
        return out

    def prune(self, before_frame: int) -> None:
        for g in [k for k in self._rows if k < before_frame]:
            del self._rows[g]
            self._wsum.pop(g, None)
