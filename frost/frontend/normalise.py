"""Per-feature normalisation variants N0/N1/N2 (spec §4.2).

N0: per-window stats (v1 behaviour).
N1: session running stats (cumulative per-bin mean/var over all frames seen,
    seeded from the first >=2 s; before seeding completes falls back to N0).
N2: blend — mean/std are the average of window and running stats.

Std convention matches mel_frontend's torch default (unbiased, ddof=1)
for the window stats; running stats use population variance with the
count/(count-1) correction so scales are comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-5
SEED_FRAMES = 200  # 2 s at 10 ms hop


@dataclass
class RunningStats:
    count: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None  # sum of squared deviations (Welford)

    def update(self, frames: np.ndarray) -> None:
        """frames: [80,T] raw log-mel slice."""
        x = np.asarray(frames, dtype=np.float64)
        n = x.shape[1]
        if n == 0:
            return
        batch_mean = x.mean(axis=1)
        batch_m2 = ((x - batch_mean[:, None]) ** 2).sum(axis=1)
        if self.count == 0:
            self.count = n
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + batch_m2 + delta ** 2 * (self.count * n / total)
        self.count = total

    def mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        var = self.m2 / max(self.count - 1, 1) if self.count > 1 else self.m2
        return self.mean, np.sqrt(np.maximum(var, 0.0))


def normalize(raw_slice: np.ndarray, mode: str = "N0",
              running: RunningStats | None = None,
              seed: bool = True) -> tuple[np.ndarray, RunningStats | None]:
    """Normalize raw_slice [80,T]. Returns (normalized, running_stats).

    N1/N2 update `running` with this slice first (window included in its own
    stats, like NeMo online normalization over cache+chunk), except seeding:
    until SEED_FRAMES accumulated, N1 behaves as N0 while accumulating.
    """
    x = np.asarray(raw_slice, dtype=np.float64)
    w_mean = x.mean(axis=1, keepdims=True)
    w_std = x.std(axis=1, keepdims=True, ddof=1) if x.shape[1] > 1 else np.ones_like(w_mean)
    if mode == "N0":
        return (x - w_mean) / (w_std + EPS), running
    if mode not in ("N1", "N2"):
        raise ValueError(f"unknown norm mode {mode!r} (expected N0/N1/N2)")
    if running is None:
        running = RunningStats()
    running.update(x)
    if running.count < SEED_FRAMES and seed:
        return (x - w_mean) / (w_std + EPS), running
    r_mean, r_std = running.mean_std()
    r_mean = r_mean[:, None]
    r_std = r_std[:, None]
    if mode == "N1":
        return (x - r_mean) / (r_std + EPS), running
    # N2 blend of stats
    b_mean = 0.5 * (w_mean + r_mean)
    b_std = 0.5 * (w_std + r_std)
    return (x - b_mean) / (b_std + EPS), running
