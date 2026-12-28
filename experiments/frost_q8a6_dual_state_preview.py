#!/usr/bin/env python3
"""Q8/A6 same-model lookahead preview validation (no training)."""
from __future__ import annotations

import numpy as np

from experiments import exp1a_lookahead as e1a
from experiments import wave17_step3_small_e_baseline as s3
from frost.stream import lookahead_preview as lp


class DualStatePreviewAdapter(s3.TinyRawMelAdapter):
    """Stable Step-3 stream plus isolated, display-only lookahead events."""

    def __init__(self, encoder, tdt_decoder, cfg, raw_mel: np.ndarray, *, segment_id="segment"):
        if not isinstance(encoder, e1a.LookaheadEncoder):
            raise TypeError("DualStatePreviewAdapter requires exp1a_lookahead.LookaheadEncoder")
        self.segment_id = str(segment_id)
        self.preview_events: list[dict] = []
        self.preview_decode_s = 0.0
        super().__init__(encoder, tdt_decoder, cfg, raw_mel)

    def reset(self, timeline) -> None:
        super().reset(timeline)
        self.preview_events = []
        self.preview_decode_s = 0.0

    def _consume(self, chunks) -> None:
        for ch in chunks:
            # Stable core and its timeline event are always completed first.
            super()._consume([ch])
            if not hasattr(ch, "lookahead_frames"):
                raise RuntimeError(f"missing lookahead capture on chunk {getattr(ch, 'chunk', '?')}")
            batch = lp.speculate_lookahead(
                self.tdt, ch.lookahead_frames, chunk_index=int(ch.chunk),
                emitted_before=int(ch.emitted_before), join_recorder=self.join_recorder)
            event_wall_s = float(self.timeline.clock.now()) - float(self.timeline.start_abs)
            event = lp.build_preview_event(
                self.segment_id, int(ch.chunk), batch.tokens,
                encoder_start=int(ch.emitted_before + ch.core),
                encoder_end=int(ch.emitted_before + ch.T_new),
                next_core_start=int(ch.emitted_after),
                next_core_end=int(ch.emitted_after + self.cfg.core_q),
                event_wall_s=event_wall_s)
            self.preview_events.append(event)
            self.preview_decode_s += float(batch.decode_s)


def evaluate_preview_item(encoder, tdt_decoder, session, raw_mel: np.ndarray, item: dict,
                          cfg: s3.GeometryConfig, wn, *, baseline_by_key: dict[str, dict],
                          clock=None) -> dict:
    """Evaluate through stock Step-3 pacing, then attach isolated preview evidence."""
    holder = {}

    def factory(enc, tdt, geometry, raw):
        adapter = DualStatePreviewAdapter(
            enc, tdt, geometry, raw, segment_id=str(item["key"]))
        holder["adapter"] = adapter
        return adapter

    row = s3.evaluate_paced_item(
        encoder, tdt_decoder, session, raw_mel, item, cfg, wn,
        clock=clock, adapter_factory=factory)
    key = str(item["key"])
    if key not in baseline_by_key:
        raise KeyError(f"saved Q8/A6 baseline has no row for {key}")
    adapter = holder["adapter"]
    events = list(adapter.preview_events)
    row.update({
        "preview_events": events,
        "preview_decode_s": round(float(adapter.preview_decode_s), 6),
        "preview_survival": lp.preview_survival(events, row["trace"]),
        "preview_measurement_label": "MEASURED",
        "preview_alignment_clock": "model_clock",
        "preview_gate_eligible": False,
        "final_identity": lp.final_identity(row, baseline_by_key[key]),
    })
    return row
