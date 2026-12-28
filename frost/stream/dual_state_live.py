"""Live dual-state event generation without HTTP, pacing, or ORT dependencies."""
from __future__ import annotations

import copy
import time

from frost.stream import lookahead_preview as lp


class DualStateEventStream:
    """Stable TDT stream plus isolated lookahead preview/commit/final events."""

    def __init__(self, tdt, join_recorder, segment_id: str, *, core_q: int = 8):
        self.tdt = tdt
        self.join_recorder = join_recorder
        self.segment_id = str(segment_id)
        self.core_q = int(core_q)
        self.events: list[dict] = []
        self.preview_events: list[dict] = []
        self.committed_events: list[dict] = []
        self.finalized_events: list[dict] = []
        self.chunks: list = []
        self.stable_decode_s = 0.0
        self.preview_decode_s = 0.0
        self.finished = False

    def process(self, chunks, *, event_wall_s: float, t_expected: int | None = None,
                clock=None) -> list[dict]:
        """Consume chunks, reading an optional live clock after each decode phase."""
        if self.finished:
            raise RuntimeError("dual-state stream is finished")
        emitted = []
        for ch in chunks:
            decode_start = time.perf_counter()
            records = self.tdt.feed(ch.frames)
            stable_decode_s = time.perf_counter() - decode_start
            self.stable_decode_s += stable_decode_s
            ch.dec_s = float(getattr(ch, "dec_s", 0.0) or 0.0) + stable_decode_s
            ch.tokens = records
            ch.tokens_cumulative = len(self.tdt.pieces)
            ch.joiner = dict(self.tdt.last_feed_stats or {})
            ch.join_stats = (dict(self.tdt.last_join_stats)
                             if self.tdt.last_join_stats is not None else None)
            self.chunks.append(ch)
            committed_wall = float(clock()) if clock is not None else float(event_wall_s)
            committed_tokens = []
            for source in records:
                token = copy.deepcopy(dict(source))
                token["lag_s"] = committed_wall - float(token["t_s"])
                committed_tokens.append(token)
            committed = {
                "event_type": "words_committed", "segment_id": self.segment_id,
                "revision": int(ch.chunk), "revisable": False,
                "text": self.tdt.text, "visible_text": self.tdt.text,
                "tokens": committed_tokens, "event_wall_s": committed_wall,
                "alignment_clock": "model_clock", "gate_eligible": False,
            }
            self.committed_events.append(committed)
            self.events.append(committed)
            emitted.append(committed)

            batch = lp.speculate_lookahead(
                self.tdt, ch.lookahead_frames, chunk_index=int(ch.chunk),
                emitted_before=int(ch.emitted_before + ch.core),
                join_recorder=self.join_recorder)
            self.preview_decode_s += float(batch.decode_s)
            preview_wall = float(clock()) if clock is not None else float(event_wall_s)
            next_core_end = int(ch.emitted_after + self.core_q)
            if t_expected is not None:
                next_core_end = min(next_core_end, int(t_expected))
            preview = lp.build_preview_event(
                self.segment_id, int(ch.chunk), batch.tokens,
                encoder_start=int(ch.emitted_before + ch.core),
                encoder_end=int(ch.emitted_before + ch.T_new),
                next_core_start=int(ch.emitted_after),
                next_core_end=next_core_end,
                event_wall_s=preview_wall)
            committed_text = self.tdt.text
            preview.update({
                "committed_text": committed_text, "preview_text": preview["text"],
                "visible_text": " ".join(x for x in (committed_text, preview["text"]) if x).strip(),
            })
            self.preview_events.append(preview)
            self.events.append(preview)
            emitted.append(preview)
        return emitted

    def finish(self, *, event_wall_s: float, t_expected: int) -> list[dict]:
        if self.finished:
            return list(self.finalized_events)
        for event in self.preview_events:
            event["next_core_end"] = min(int(event["next_core_start"]) + self.core_q, int(t_expected))
        final = {
            "event_type": "segment_finalized", "segment_id": self.segment_id,
            "revision": len(self.preview_events), "revisable": False,
            "text": self.tdt.text, "visible_text": self.tdt.text,
            "final_token_count": len(self.tdt.trace), "event_wall_s": float(event_wall_s),
            "alignment_clock": "model_clock", "gate_eligible": False,
        }
        self.finalized_events.append(final)
        self.events.append(final)
        self.finished = True
        return [final]
