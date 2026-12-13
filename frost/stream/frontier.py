"""Frontier controller: which words may commit now (spec §4.5).

f = min(right-context guard, multi-window agreement), raised by the pause
accelerator (blank run = natural boundary), and force-committed (logged)
if nothing has committed for T_FORCE seconds of audio. Frontier never
moves backward. Words commit only whole, with end frame <= frontier,
and never the last word of the active hypothesis (needs a successor)
unless forced/final.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FrontierConfig:
    r_min_frames: int = 16        # right-context guard (1.28 s @80ms, 0.64 s @40ms)
    r_force_frames: int = 50      # forced commit keeps this much tail
    pause_blank_frames: int = 6   # blank run that counts as a boundary
    pause_right_frames: int = 4   # min frames after run start before pause commits
    force_after_s: float = 6.0    # audio-time without commit -> forced commit
    agree_k: int = 2              # consecutive decodes that must agree


@dataclass
class FrontierController:
    config: FrontierConfig = field(default_factory=FrontierConfig)
    frontier: int = 0
    last_commit_audio_s: float = 0.0
    forced_count: int = 0
    commit_count: int = 0
    _recent: list[list[dict]] = field(default_factory=list)

    def observe(self, words: list[dict]) -> None:
        self._recent.append(words)
        if len(self._recent) > self.config.agree_k:
            self._recent.pop(0)

    def _agreed_end(self, current: list[dict]) -> int:
        if len(self._recent) < self.config.agree_k:
            return self.frontier
        lists = self._recent + [current]
        end = self.frontier
        for i in range(min(len(x) for x in lists)):
            if all(x[i]["text"] == lists[0][i]["text"] for x in lists[1:]):
                end = lists[0][i]["f1"]
            else:
                break
        return max(end, self.frontier)

    def frontier_for(self, newest_frame: int, current_words: list[dict],
                     blank_runs: list[tuple[int, int]], now_audio_s: float,
                     frame_s: float) -> tuple[int, bool]:
        cfg = self.config
        f_ctx = newest_frame - cfg.r_min_frames
        f = min(f_ctx, self._agreed_end(current_words))
        f = max(f, self.frontier)
        # pause accelerator: commit up to a qualifying blank-run start
        for s, e in blank_runs:
            if e - s >= cfg.pause_blank_frames and s >= self.frontier \
                    and newest_frame - s >= cfg.pause_right_frames:
                f = max(f, s)
        forced = False
        if now_audio_s - self.last_commit_audio_s > cfg.force_after_s:
            cand = newest_frame - cfg.r_force_frames
            if cand > f:
                f = cand
                forced = True
        return max(f, self.frontier), forced

    def note_commit(self, frame: int, now_audio_s: float, forced: bool) -> None:
        if frame > self.frontier:
            self.frontier = frame
        self.last_commit_audio_s = now_audio_s
        self.commit_count += 1
        if forced:
            self.forced_count += 1
        self._recent = []
