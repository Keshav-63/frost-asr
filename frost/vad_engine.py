"""VAD-segment hybrid session for IndicConformer (no training).

Measured motivation (long10_hi, 121.7 s): sliding-window ctxwin commits
frames with truncated context on both sides (WER 19.1-35.6%). Segmenting at
natural silence boundaries and decoding each segment whole restores
near-training conditions inside the segment (utterance-level per_feature
stats, full bidirectional context, silence as free right padding):
WER 14.61% at RTF 0.087 vs ctxwin 19.1% at RTF 0.52 (offline ref 9.98%).

Streaming semantics: audio is pushed incrementally; a Silero VAD watches the
stream and emits a segment when speech ends. That segment is decoded once
with the unchanged offline graph and its text is committed immutably.
Commit latency = segment length + decode. A max_seg_s force-cut bounds
latency/memory on speech without pauses. Compute ≈ 1x replay (each sample
decoded once, plus pad overlap).

Deps (numpy/torch/sherpa_onnx/onnxruntime) are VM-side, imported lazily.
`append_segment_text` is pure python and unit-tested locally.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

from frost.types import StreamMetrics, TokenEvent


def append_segment_text(committed: str, segment: str) -> tuple[str, str]:
    """Append one decoded segment's text. Returns (new_full, delta_to_emit).

    Committed text is a strict prefix of the result (immutability invariant).
    """
    seg = segment.strip()
    if not seg:
        return committed, ""
    if not committed:
        return seg, seg
    return committed + " " + seg, " " + seg


class VadSegmentSession:
    mode = "vad_segment"

    def __init__(self, *, onnx_path: str, nemo_path: str, tokens_path: str,
                 vad_model_path: str, threshold: float = 0.5,
                 min_silence_s: float = 0.5, min_speech_s: float = 0.3,
                 pad_s: float = 0.4, max_seg_s: float = 20.0,
                 threads: int = 1) -> None:
        import numpy as np
        import onnxruntime as ort
        import sherpa_onnx
        import torch

        self._np = np
        self._torch = torch
        from frost.context_engine import _shared_resources, collapse_ids
        from frost.nemo_conformer import mel_frontend

        self._collapse_ids = collapse_ids
        self._mel_frontend = mel_frontend
        # Shared cache: per-session .nemo extraction costs ~14 s otherwise.
        self._fb, self._win, self._sess, self._tokens = _shared_resources(
            onnx_path, nemo_path, tokens_path, threads)

        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = vad_model_path
        vad_cfg.silero_vad.threshold = threshold
        vad_cfg.silero_vad.min_silence_duration = min_silence_s
        vad_cfg.silero_vad.min_speech_duration = min_speech_s
        vad_cfg.sample_rate = 16000
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=600)

        self.pad_samp = int(pad_s * 16000)
        self.max_seg_samp = int(max_seg_s * 16000)
        self._chunks: list = []
        self._samples_seen = 0
        self._decoded_up_to = 0  # sample index already committed (excl. pad lookback)
        self._committed_text = ""
        self._decoded_s = 0.0
        self.metrics = StreamMetrics()
        self._t0 = time.perf_counter()
        self._finalized = False

    # -- internals --------------------------------------------------------
    def _decode_range(self, lo: int, hi: int) -> str:
        """Decode waveform[start:end] (with pad) as one utterance; return text."""
        np, torch = self._np, self._torch
        buf = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        seg = buf[max(0, lo - self.pad_samp): min(len(buf), hi + self.pad_samp)]
        self._decoded_s += len(seg) / 16000.0
        self.metrics.reused_frames += len(seg)
        if len(seg) < 1600:  # <0.1 s: nothing decodable
            return ""
        wave = torch.from_numpy(np.asarray(seg, dtype=np.float32))
        with torch.no_grad():
            mel = self._mel_frontend(wave, self._fb, self._win, normalize="per_feature")
        feed = {self._sess.get_inputs()[0].name: mel.numpy()[None].astype(np.float32),
                self._sess.get_inputs()[1].name: np.array([mel.shape[1]], dtype=np.int64)}
        outs = self._sess.run(None, feed)
        logprobs = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"),
                       key=lambda o: o.size)[0]
        hindi = logprobs[:, list(range(1536, 1792)) + [5632]]
        return self._collapse_ids(hindi.argmax(-1).tolist(), self._tokens)

    def _commit_range(self, lo: int, hi: int, events: list[TokenEvent]) -> None:
        if hi <= lo:
            return
        text = self._decode_range(lo, hi)
        self._decoded_up_to = max(self._decoded_up_to, hi)
        new_full, delta = append_segment_text(self._committed_text, text)
        self._committed_text = new_full
        if delta:
            now = time.perf_counter() - self._t0
            if self.metrics.first_token_latency_ms is None:
                self.metrics.first_token_latency_ms = now * 1000.0
            events.append(TokenEvent(token_id="words", text=delta, emit_time_s=now,
                                     start_time_s=lo / 16000.0, end_time_s=hi / 16000.0,
                                     stability="committed"))

    def _drain_vad_segments(self, events: list[TokenEvent]) -> None:
        while not self._vad.empty():
            seg = self._vad.front  # property; .start is in SAMPLES
            self._vad.pop()
            start = int(seg.start)
            end = start + len(seg.samples)
            if end <= self._decoded_up_to:
                continue
            self._commit_range(max(start, self._decoded_up_to), end, events)

    def _force_cut(self, events: list[TokenEvent]) -> None:
        # No-pause speech: decode oldest uncommitted audio at max_seg_s.
        while self._samples_seen - self._decoded_up_to >= self.max_seg_samp:
            self._commit_range(self._decoded_up_to,
                               self._decoded_up_to + self.max_seg_samp, events)

    # -- public API ---------------------------------------------------------
    @property
    def committed_text(self) -> str:
        return self._committed_text

    @property
    def certificate(self) -> dict:
        return {
            "mode": self.mode,
            "encode_once": False,
            "exact_supported": False,
            "black_box_supported": True,
            "native_streaming_supported": False,
            "replayed_audio_s": self._decoded_s,
            "pad_s": self.pad_samp / 16000.0,
            "max_seg_s": self.max_seg_samp / 16000.0,
            "limitations": ["vad_segment: commit at segment end (latency ~= segment length)",
                            "segments split at silence; hard force-cut at max_seg_s on pause-free speech"],
        }

    @property
    def replay_ratio(self) -> float:
        a = self.metrics.audio_duration_s
        return self._decoded_s / a if a > 0 else 0.0

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:
        np = self._np
        arr = np.asarray(samples, dtype=np.float32)
        if sample_rate != 16000:
            n_out = int(round(len(arr) * 16000 / sample_rate))
            idx = np.linspace(0, len(arr) - 1, n_out)
            arr = np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)
        self._chunks.append(arr)
        self._samples_seen += len(arr)
        self.metrics.audio_duration_s += len(arr) / 16000.0
        self.metrics.new_frames += len(arr)
        self._vad.accept_waveform(arr)
        events: list[TokenEvent] = []
        self._drain_vad_segments(events)
        self._force_cut(events)
        return events

    def finalize(self):
        from frost.engine import FinalResult

        if not self._finalized:
            self._finalized = True
            events: list[TokenEvent] = []
            self._vad.flush()
            self._drain_vad_segments(events)
            self._force_cut(events)
            # Tail with no complete VAD segment: decode as final segment.
            if self._samples_seen - self._decoded_up_to >= int(0.3 * 16000):
                self._commit_range(self._decoded_up_to, self._samples_seen, events)
            self.metrics.compute_time_s = time.perf_counter() - self._t0
        return FinalResult(self._committed_text, self._committed_text, self.mode, self.metrics)


class EnglishVadSegmentSession:
    """Text-level VAD-segment session for sherpa offline recognizers (English).

    Same streaming semantics as VadSegmentSession (Silero server-side, decode
    once per completed segment, immutable append commits, force-cut bound) but
    decode is one sherpa OfflineRecognizer pass per segment -- no torch, no
    .nemo frontend, no vocab masking. Buffer is a pruned deque: retained audio
    <= max_seg + pad + one push chunk (~1 MB), vs the Hindi class retaining
    the whole session. No provisionals in v1; no EvidenceGate (disjoint
    segment texts would stall it -- append_segment_text gives the same
    immutability invariant with zero holdback).
    """

    mode = "en_vad_segment"

    def __init__(self, recognizer=None, *, vad_model_path: str,
                 threshold: float = 0.5, min_silence_s: float = 0.5,
                 min_speech_s: float = 0.3, pad_s: float = 0.4,
                 max_seg_s: float = 15.0, vad_buffer_s: int = 600,
                 provisional_step_s: float = 0.75, provisional_min_s: float = 0.6,
                 onnx_path: str | None = None, frontend_path: str | None = None,
                 tokens_path: str | None = None, ws_boost: float | None = None,
                 beam_width: int = 16, threads: int = 1) -> None:
        import numpy as np
        import sherpa_onnx

        self._np = np
        self._rec = recognizer  # shared OfflineRecognizer (engine-owned); None in logit mode
        self._logit = onnx_path is not None
        self._ws_boost = ws_boost
        self._beam_width = beam_width
        self._ws_paths = None
        self._tokens = None
        self._fb = self._win = self._sess = None
        if self._logit:
            from frost.context_engine import _shared_resources

            self._fb, self._win, self._sess, self._tokens = _shared_resources(
                onnx_path, None, tokens_path, threads, frontend_path=frontend_path)
            self._blank = len(self._tokens) - 1
            self._in_name = self._sess.get_inputs()[0].name
            self._len_name = self._sess.get_inputs()[1].name
            if ws_boost is not None:
                from frost.decode.hotwords import TECH_PACK, hotword_paths

                self._ws_paths = hotword_paths(TECH_PACK, self._tokens)
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = vad_model_path
        vad_cfg.silero_vad.threshold = threshold
        vad_cfg.silero_vad.min_silence_duration = min_silence_s
        vad_cfg.silero_vad.min_speech_duration = min_speech_s
        vad_cfg.sample_rate = 16000
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=vad_buffer_s)
        self.pad_samp = int(pad_s * 16000)
        self.max_seg_samp = int(max_seg_s * 16000)
        self._prov_step_samp = int(provisional_step_s * 16000)
        self._prov_min_samp = int(provisional_min_s * 16000)
        self._chunks: deque = deque()  # (start_samp, arr) absolute-indexed
        self._samples_seen = 0
        self._decoded_up_to = 0
        self._committed_text = ""
        self._decoded_s = 0.0
        self.metrics = StreamMetrics()
        self._t0 = time.perf_counter()
        self._finalized = False
        self._next_prov_at = self._prov_min_samp
        self._prov_span_start = 0
        self._last_prov_text = ""

    # -- internals --------------------------------------------------------
    def _maybe_provisional(self, events: list[TokenEvent]) -> None:
        """Segment-local provisional decode (phase-2, bounded by max_seg_s).

        Decodes only the current open segment [decoded_up_to, samples_seen]
        -- cost independent of session length. Emitted as a replace-in-place
        snapshot (stability='provisional'); never committed, superseded by
        the whole-segment decode at segment end. Cadence adapts to measured
        decode duration (skip-if-late: next check is samples_seen-based)."""
        if self._decoded_up_to != self._prov_span_start:
            self._prov_span_start = self._decoded_up_to
            self._last_prov_text = ""
        span = self._samples_seen - self._decoded_up_to
        if span < self._prov_min_samp or self._samples_seen < self._next_prov_at:
            return
        t0 = time.perf_counter()
        text = self._decode_range(self._decoded_up_to, self._samples_seen, provisional=True)
        dt = time.perf_counter() - t0
        step = max(self._prov_step_samp, int(1.5 * dt * 16000))
        self._next_prov_at = self._samples_seen + min(step, int(4.0 * 16000))
        if text and text != self._last_prov_text:
            self._last_prov_text = text
            events.append(TokenEvent(token_id="words", text=text,
                                     emit_time_s=time.perf_counter() - self._t0,
                                     start_time_s=self._decoded_up_to / 16000.0,
                                     end_time_s=self._samples_seen / 16000.0,
                                     stability="provisional"))

    def _slice(self, lo: int, hi: int):
        np = self._np
        parts = [a[max(0, lo - s): min(len(a), hi - s)]
                 for s, a in self._chunks if s < hi and s + len(a) > lo]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def _prune(self) -> None:
        cut = self._decoded_up_to - self.pad_samp
        while self._chunks and self._chunks[0][0] + len(self._chunks[0][1]) <= cut:
            self._chunks.popleft()

    def _decode_range(self, lo: int, hi: int, provisional: bool = False) -> str:
        seg = self._slice(lo, hi)
        self._decoded_s += len(seg) / 16000.0
        self.metrics.reused_frames += len(seg)
        if len(seg) < 1600:  # <0.1 s: nothing decodable
            return ""
        if self._logit:
            return self._decode_range_logit(seg, provisional)
        s = self._rec.create_stream()
        s.accept_waveform(16000, seg)
        self._rec.decode_stream(s)
        return s.result.text.strip()

    def _decode_range_logit(self, seg, provisional: bool = False) -> str:
        """ORT frame decode: beam (alpha=0) + CTC-WS spotter for commits;
        greedy argmax collapse for provisionals (cheap, display-only)."""
        import torch

        from frost.decode.ctc_ws import greedy_word_spans, spot_hotwords
        from frost.decode.prefix_beam import decode_prefix, prefix_beam_search
        from frost.nemo_conformer import mel_frontend

        np = self._np
        wave = torch.from_numpy(np.asarray(seg, dtype=np.float32))
        with torch.no_grad():
            mel = mel_frontend(wave, self._fb, self._win, normalize="per_feature")
        outs = self._sess.run(None, {self._in_name: mel.numpy()[None].astype(np.float32),
                                     self._len_name: np.array([mel.shape[1]], dtype=np.int64)})
        logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"),
                   key=lambda o: o.size)[0].astype(np.float64)
        m = logp.max(axis=-1, keepdims=True)
        logp = logp - (m + np.log(np.exp(logp - m).sum(axis=-1, keepdims=True)))
        ids = logp.argmax(-1)
        if provisional:
            words = greedy_word_spans(ids.tolist(), self._tokens, self._blank)
            return " ".join(w["text"] for w in words)
        best, _ = prefix_beam_search(logp, self._tokens, self._blank,
                                     beam_width=self._beam_width, alpha=0.0)
        text = decode_prefix(best, self._tokens)
        if self._ws_paths:
            words = greedy_word_spans(ids.tolist(), self._tokens, self._blank)
            texts, acc = spot_hotwords(logp, words, self._ws_paths, self._blank,
                                       boost=self._ws_boost, margin=0.0)
            if acc:
                text = " ".join(texts)
        return text

    def _commit_range(self, lo: int, hi: int, events: list[TokenEvent]) -> None:
        if hi <= lo:
            return
        # Pad clamped inside [decoded_up_to, samples_seen]: prevents
        # re-decoding the previous segment's tail (duplicate words) --
        # text-level decode of overlapping speech would emit them again.
        dlo = max(self._decoded_up_to, lo - self.pad_samp)
        dhi = min(self._samples_seen, hi + self.pad_samp)
        text = self._decode_range(dlo, dhi)
        self._decoded_up_to = max(self._decoded_up_to, hi)
        new_full, delta = append_segment_text(self._committed_text, text)
        self._committed_text = new_full
        if delta:
            now = time.perf_counter() - self._t0
            if self.metrics.first_token_latency_ms is None:
                self.metrics.first_token_latency_ms = now * 1000.0
            events.append(TokenEvent(token_id="words", text=delta, emit_time_s=now,
                                     start_time_s=lo / 16000.0, end_time_s=hi / 16000.0,
                                     stability="committed"))

    def _drain_vad_segments(self, events: list[TokenEvent]) -> None:
        while not self._vad.empty():
            seg = self._vad.front  # property; .start is in SAMPLES
            self._vad.pop()
            start = int(seg.start)
            end = start + len(seg.samples)
            if end <= self._decoded_up_to:
                continue
            self._commit_range(max(start, self._decoded_up_to), end, events)

    def _force_cut(self, events: list[TokenEvent]) -> None:
        while self._samples_seen - self._decoded_up_to >= self.max_seg_samp:
            self._commit_range(self._decoded_up_to,
                               self._decoded_up_to + self.max_seg_samp, events)

    # -- public API ---------------------------------------------------------
    @property
    def committed_text(self) -> str:
        return self._committed_text

    @property
    def certificate(self) -> dict:
        return {
            "mode": self.mode,
            "encode_once": False,
            "exact_supported": False,
            "black_box_supported": True,
            "native_streaming_supported": False,
            "replayed_audio_s": self._decoded_s,
            "pad_s": self.pad_samp / 16000.0,
            "max_seg_s": self.max_seg_samp / 16000.0,
            "limitations": ["en_vad_segment: commit at segment end (latency ~= segment length)",
                            "hard force-cut at max_seg_s on pause-free speech",
                            "segment-local provisionals between commits (replace-in-place snapshots)"],
        }

    @property
    def replay_ratio(self) -> float:
        a = self.metrics.audio_duration_s
        return self._decoded_s / a if a > 0 else 0.0

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:
        np = self._np
        arr = np.asarray(samples, dtype=np.float32)
        if sample_rate != 16000:
            n_out = int(round(len(arr) * 16000 / sample_rate))
            idx = np.linspace(0, len(arr) - 1, n_out)
            arr = np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)
        self._chunks.append((self._samples_seen, arr))
        self._samples_seen += len(arr)
        self.metrics.audio_duration_s += len(arr) / 16000.0
        self.metrics.new_frames += len(arr)
        for i in range(0, len(arr), 1600):  # canonical <=100 ms VAD feeding
            self._vad.accept_waveform(arr[i:i + 1600])
        events: list[TokenEvent] = []
        self._drain_vad_segments(events)
        self._force_cut(events)
        self._maybe_provisional(events)
        self._prune()
        return events

    def finalize(self):
        from frost.engine import FinalResult

        if not self._finalized:
            self._finalized = True
            events: list[TokenEvent] = []
            self._vad.flush()
            self._drain_vad_segments(events)
            self._force_cut(events)
            if self._samples_seen - self._decoded_up_to >= int(0.3 * 16000):
                self._commit_range(self._decoded_up_to, self._samples_seen, events)
            self._prune()
            self.metrics.compute_time_s = time.perf_counter() - self._t0
        return FinalResult(self._committed_text, self._committed_text, self.mode, self.metrics)
