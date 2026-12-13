"""Grid-aligned window scheduler (spec §4.1).

Every window start/end is a multiple of FRAME_SAMPLES (= hop x subsampling,
from the model manifest — never hardcoded here). Windows start on a fixed
step grid from sample 0; a window is emitted only when fully fed, except the
final partial window at finalize (flagged final=True).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WindowGrid:
    window_s: float
    step_s: float
    frame_samples: int  # from manifest: hop(160) * subsampling
    sample_rate: int = 16000

    def __post_init__(self):
        if int(self.window_s * self.sample_rate) % self.frame_samples != 0:
            raise ValueError("window_s must align to encoder frame grid")
        if int(self.step_s * self.sample_rate) % self.frame_samples != 0:
            raise ValueError("step_s must align to encoder frame grid")

    @property
    def window_samples(self) -> int:
        return int(self.window_s * self.sample_rate)

    @property
    def step_samples(self) -> int:
        return int(self.step_s * self.sample_rate)

    def frame_index(self, sample: int) -> int:
        return sample // self.frame_samples

    def windows_upto(self, fed_samples: int, final: bool = False) -> list[tuple[int, int, bool]]:
        """All grid windows starting before fed_samples.

        Returns [(start_sample, end_sample, is_final_partial), ...] in order.
        Non-final windows are only returned when fully fed; the final partial
        window (clipped at fed_samples) is returned once when final=True."""
        out = []
        start = 0
        while start < fed_samples:
            end = start + self.window_samples
            if end <= fed_samples:
                out.append((start, end, False))
            elif final:
                out.append((start, fed_samples, True))
                break
            else:
                break
            start += self.step_samples
        return out

    def start_for(self, end_sample: int, commit_frontier_sample: int, l_ctx_s: float = 3.0) -> int:
        """Grid window start for a window ending at end_sample (spec §4.1):
        never starts inside uncommitted speech (keeps L_CTX of committed
        audio as left context), aligned down to the step grid."""
        earliest = max(0, commit_frontier_sample - int(l_ctx_s * self.sample_rate))
        natural = max(0, end_sample - self.window_samples)
        start = max(earliest, natural)
        return (start // self.step_samples) * self.step_samples
