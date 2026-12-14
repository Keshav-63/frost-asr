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


def token_word_spans(tokens: list, timestamps: list, lo_samp: int,
                     frame_s: float = 0.08, logprobs: list | None = None) -> list[dict]:
    """Group sherpa offline tokens into words with absolute end samples.

    Timestamps are per-token start times (seconds, frame-quantized); word
    end = last token start + one frame. A new word starts at a token with
    a leading space/'▁'. Pure python, unit-tested locally.
    """
    words: list[dict] = []
    cur: list[int] = []
    for i, tok in enumerate(tokens):
        if cur and (tok.startswith(" ") or tok.startswith("▁")):
            words.append(_close_word(tokens, timestamps, cur, lo_samp, frame_s, logprobs))
            cur = []
        cur.append(i)
    if cur:
        words.append(_close_word(tokens, timestamps, cur, lo_samp, frame_s, logprobs))
    return words


def _close_word(tokens, timestamps, idxs, lo_samp, frame_s, logprobs=None) -> dict:
    text = "".join(tokens[i] for i in idxs).replace("▁", " ").strip()
    end_s = float(timestamps[idxs[-1]]) + frame_s if idxs[-1] < len(timestamps) else 0.0
    start_s = float(timestamps[idxs[0]]) if idxs[0] < len(timestamps) else 0.0
    min_lp = None
    if logprobs is not None and len(logprobs) > idxs[-1]:
        min_lp = float(min(float(logprobs[i]) for i in idxs))
    return {"text": text, "end_samp": lo_samp + int(round(end_s * 16000)),
            "start_samp": lo_samp + int(round(start_s * 16000)),
            "tok0": idxs[0], "tok1": idxs[-1] + 1, "min_logprob": min_lp}


def common_prefix_len(a: list, b: list) -> int:
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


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
            # Read start/len BEFORE pop(): sherpa clears seg.samples on pop,
            # so pop-then-read silently yields end==start and every VAD
            # segment was skipped (commits came only from force-cut/tail).
            start = int(seg.start)
            end = start + len(seg.samples)
            self._vad.pop()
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
            self._finalizing = True  # suppress provisional decodes during finalize
            # 660ms zero tail-pad: TDT/CTC need trailing silence frames to
            # flush final tokens (measured: recovers lost tail words).
            # RMS-gated like English: padding cleanly-ended audio hallucinates.
            pad_n = 0
            _np = self._np
            tail_parts, need = [], 1600
            for arr in reversed(self._chunks):
                tail_parts.append(_np.asarray(arr, dtype=_np.float32)[-need:])
                need -= len(tail_parts[-1])
                if need <= 0:
                    break
            if tail_parts:
                tail = _np.concatenate(tail_parts[::-1])
                rms = float(_np.sqrt(_np.mean(tail.astype(_np.float64) ** 2))) if len(tail) else 0.0
            else:
                rms = 0.0
            if rms >= 0.01:
                pad_n = int(0.66 * 16000)
                self.push_audio(self._np.zeros(pad_n, dtype=self._np.float32), 16000)
            events: list[TokenEvent] = []
            self._vad.flush()
            self._drain_vad_segments(events)
            self._force_cut(events)
            # Tail with no complete VAD segment: decode as final segment.
            # hi excludes the 660ms pad (mirrors English session): avoids
            # re-decoding pad-adjacent speech into duplicated final words.
            if self._samples_seen - pad_n - self._decoded_up_to >= int(0.3 * 16000):
                self._commit_range(self._decoded_up_to, self._samples_seen - pad_n, events)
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
                 intra_commit: bool = True, intra_guard_s: float = 1.28,
                 intra_min_seg_s: float = 6.0, intra_agree: int = 2,
                 intra_min_logprob: float | None = -0.3,
                 onnx_path: str | None = None, frontend_path: str | None = None,
                 tokens_path: str | None = None, ws_boost: float | None = None,
                 beam_width: int = 16, threads: int = 1,
                 prov_recognizer=None) -> None:
        import numpy as np
        import sherpa_onnx

        self._np = np
        self._rec = recognizer  # shared OfflineRecognizer (engine-owned); None in logit mode
        # Optional display-only provisional recognizer (e.g. Parakeet-110M):
        # legacy provisional decodes run 2.7-3.5x faster on it; commits and
        # intra decodes always use the main recognizer. Measured churn ~16%.
        self._prov_rec = prov_recognizer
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
        # Intra-segment commits (text mode): words lock during speech once
        # they end >=guard behind the live edge AND agree across two
        # consecutive provisional decodes (LocalAgreement-2). Segment-end
        # decode then only finalizes the uncommitted tail (word-timestamp
        # filtered), bounding commit lag to ~guard+step+decode instead of
        # the whole segment length. Logit mode keeps segment-final commits.
        self._intra_commit = intra_commit and not self._logit
        self._intra_guard_samp = int(intra_guard_s * 16000)
        # Intra-commits only engage on long pause-free segments (bench:
        # ungated intra cost +4.25 WER pts on short Monsoon utterances by
        # freezing prefix-decode errors; short segments keep whole-segment
        # decode = offline accuracy). _seg_start_samp tracks segment begin.
        self._intra_min_seg_samp = int(intra_min_seg_s * 16000)
        self._intra_agree = max(1, int(intra_agree))
        self._intra_min_logprob = intra_min_logprob
        self._seg_start_samp = 0
        self._prev_suf_words: list[str] = []
        self._suf_hist: list[list[str]] = []
        self._prov_frontier = 0

    # -- internals --------------------------------------------------------
    def _maybe_provisional_intra(self, events: list[TokenEvent]) -> None:
        """Lagged intra-segment commits + tail-only provisional (text mode).

        Decode [frontier-pad, live edge]; words ending <= frontier are
        already committed and filtered out by timestamp. A word locks once
        it (a) ends >= intra_guard behind the live edge and (b) appears
        identically in two consecutive decodes. Display provisional is the
        uncommitted suffix only."""
        if getattr(self, "_finalizing", False):
            return
        if self._decoded_up_to != self._prov_frontier:
            self._prev_suf_words = []
            self._suf_hist = []
            self._prov_frontier = self._decoded_up_to
            self._last_prov_text = ""
        span = self._samples_seen - self._decoded_up_to
        if span < self._prov_min_samp or self._samples_seen < self._next_prov_at:
            return
        # Schedule BEFORE decode (no retry storm if decode raises):
        _ltdt = getattr(self, "_last_prov_dt_s", 0.0)
        _step_pre = max(int(1.6 * 16000), int(_ltdt * 16000))
        self._next_prov_at = self._samples_seen + min(_step_pre, int(4.0 * 16000))
        t0 = time.perf_counter()
        # Trailing display window: cap decode span at 12 s (encoder is ~95%
        # of provisional cost and grows with span; swarm measurement:
        # trailing-8s saves 30-45% dt at max_seg=15, F1 0.92 vs 0.975 whole;
        # 12 s chosen so LA-3 can bootstrap commits before truncation).
        # Commits additionally require word start >= lo_d+1s when truncated,
        # so a garbled window-left-edge word can never freeze (segment-final
        # whole-tail decode remains the backstop).
        lo_full = max(0, self._decoded_up_to - self.pad_samp)
        lo_d = max(lo_full, self._samples_seen - int(12.0 * 16000))
        truncated = lo_d > lo_full
        toks, tss, _, lps = self._decode_range_words(lo_d, self._samples_seen)
        self._last_prov_dt_s = time.perf_counter() - t0
        # (next_prov_at was scheduled pre-decode above: fixed 1.6s step,
        # skip-if-late — swarm simulation: only fixed-step+LA2+gate6 meets
        # <=3s first-commit lag at sane duty (~37%).)
        if not tss or len(tss) != len(toks):
            return  # no timestamps on this export: no safe intra-commit
        words = token_word_spans(toks, tss, lo_d, logprobs=lps or None)
        suffix = self._suffix_words(words, self._decoded_up_to)
        texts = [w["text"] for w in suffix]
        # agreement across the last (intra_agree-1) snapshots at this frontier
        agree = len(texts)
        for prev in self._suf_hist[-(self._intra_agree - 1):] if self._intra_agree > 1 else []:
            agree = min(agree, common_prefix_len(texts, prev))
        if self._intra_agree > 1 and len(self._suf_hist) < self._intra_agree - 1:
            agree = 0
        guard_lim = self._samples_seen - self._intra_guard_samp
        commit_min_start = lo_d + 16000 if truncated else 0
        # Contiguity guard: suffix[0] must start near the frontier. If the
        # trailing window slid past uncommitted words, the head word is
        # absent from this decode — committing would leapfrog and permanently
        # drop it (segment-final filters end>frontier). Tolerance 0.5s covers
        # inter-word gaps + cross-decode timestamp jitter (measured 160ms);
        # true leapfrogs have multi-second gaps. When NOT truncated the
        # decode saw everything from frontier-pad onward, so a later head
        # start is genuine silence (e.g. pause before segment speech), not
        # truncation loss — contiguity relaxed (stop-final latency audit).
        contiguous = bool(suffix) and \
            (not truncated or suffix[0]["start_samp"] <= self._decoded_up_to + 8000)
        # Confidence gate (measured AUC 0.82 within agreed words): words whose
        # min token logprob < thr stay provisional; segment-final backstops.
        _lp_thr = getattr(self, "_intra_min_logprob", -0.3)
        k2 = 0
        while contiguous and k2 < agree and suffix[k2]["end_samp"] <= guard_lim \
                and suffix[k2]["start_samp"] >= commit_min_start \
                and (_lp_thr is None or suffix[k2].get("min_logprob") is None
                     or suffix[k2]["min_logprob"] >= _lp_thr):
            k2 += 1
        if k2 > 0:
            delta = "".join(toks[suffix[0]["tok0"]:suffix[k2 - 1]["tok1"]]).strip()
            lo_c = self._decoded_up_to
            hi_c = suffix[k2 - 1]["end_samp"]
            self._emit_commit(delta, lo_c, hi_c, events)
            self._decoded_up_to = hi_c
            self._prov_frontier = hi_c
            suffix = suffix[k2:]
            texts = texts[k2:]
            self._suf_hist = []
        self._prev_suf_words = texts
        self._suf_hist.append(texts)
        if len(self._suf_hist) > max(2, self._intra_agree):
            self._suf_hist = self._suf_hist[-max(2, self._intra_agree):]
        prov_text = "".join(toks[suffix[0]["tok0"]:]).strip() if suffix else ""
        if prov_text and prov_text != self._last_prov_text:
            self._last_prov_text = prov_text
            events.append(TokenEvent(token_id="words", text=prov_text,
                                     emit_time_s=time.perf_counter() - self._t0,
                                     start_time_s=self._decoded_up_to / 16000.0,
                                     end_time_s=self._samples_seen / 16000.0,
                                     stability="provisional"))

    def _maybe_provisional(self, events: list[TokenEvent]) -> None:
        """Segment-local provisional decode (phase-2, bounded by max_seg_s).

        Decodes only the current open segment [decoded_up_to, samples_seen]
        -- cost independent of session length. Emitted as a replace-in-place
        snapshot (stability='provisional'); never committed, superseded by
        the whole-segment decode at segment end. Cadence adapts to measured
        decode duration (skip-if-late: next check is samples_seen-based)."""
        if getattr(self, "_finalizing", False):
            return
        if self._intra_commit and \
                self._samples_seen - self._seg_start_samp >= self._intra_min_seg_samp:
            self._maybe_provisional_intra(events)
            return
        if self._decoded_up_to != self._prov_span_start:
            self._prov_span_start = self._decoded_up_to
            self._last_prov_text = ""
        span = self._samples_seen - self._decoded_up_to
        if span < self._prov_min_samp or self._samples_seen < self._next_prov_at:
            return
        _ltdt = getattr(self, "_last_prov_dt_s", 0.0)
        _step_pre = max(self._prov_step_samp, int(1.5 * _ltdt * 16000))
        self._next_prov_at = self._samples_seen + min(_step_pre, int(4.0 * 16000))
        t0 = time.perf_counter()
        # Trailing-12s cap (measured: suffix-F1 1.0, dt bounded ~1.3s vs
        # linear growth): post-12s display is trailing-only; committed text
        # unaffected (segment-final decode unchanged).
        seg_lo = max(self._decoded_up_to, self._samples_seen - int(12.0 * 16000))
        text = self._decode_range(seg_lo, self._samples_seen, provisional=True)
        self._last_prov_dt_s = time.perf_counter() - t0
        if text and text != self._last_prov_text:
            self._last_prov_text = text
            events.append(TokenEvent(token_id="words", text=text,
                                     emit_time_s=time.perf_counter() - self._t0,
                                     start_time_s=seg_lo / 16000.0,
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
        rec = self._prov_rec if (provisional and getattr(self, "_prov_rec", None) is not None) else self._rec
        s = rec.create_stream()
        s.accept_waveform(16000, seg)
        rec.decode_stream(s)
        return s.result.text.strip()

    def _decode_range_words(self, lo: int, hi: int):
        """Text-mode decode returning (tokens, timestamps, text, ys_log_probs)."""
        seg = self._slice(lo, hi)
        self._decoded_s += len(seg) / 16000.0
        self.metrics.reused_frames += len(seg)
        if len(seg) < 1600:
            return [], [], "", []
        s = self._rec.create_stream()
        s.accept_waveform(16000, seg)
        self._rec.decode_stream(s)
        r = s.result
        return list(r.tokens), list(r.timestamps), r.text, list(getattr(r, "ys_log_probs", []) or [])

    def _suffix_words(self, words: list[dict], frontier: int) -> list[dict]:
        """Words after the committed frontier, robust to timestamp jitter.

        Re-decodes from a shifted window re-estimate word times by ±1-2
        frames, so the last committed word can reappear with end>frontier
        (measured duplicates: 'one one', 'the the'). Filter by word START
        (< frontier-1frame ⇒ already committed region), then drop a
        leading echo of the last committed word ending near the frontier.
        Cost: a legit immediate repeat ('the the') may lose its 2nd copy —
        rarer and cheaper than boundary duplicates on every commit."""
        keep = [w for w in words
                if w["end_samp"] > frontier and w["start_samp"] >= frontier - 1280]
        committed = [w.strip(".,!?;:\"'()").lower()
                     for w in self._committed_text.split()]
        if keep and committed:
            texts = [w["text"].strip(".,!?;:\"'()").lower() for w in keep]
            # Drop the longest suffix/prefix echo (up to 4 words) whose
            # words all end near the frontier (jitter echoes), e.g.
            # committed "...just for" + suffix "just for the..." -> drop 2.
            for k in range(min(4, len(committed), len(keep)), 0, -1):
                if texts[:k] == committed[-k:] and \
                        keep[k - 1]["end_samp"] <= frontier + 5120 + 1280 * k:
                    keep = keep[k:]
                    break
        return keep

    def _emit_commit(self, text: str, lo: int, hi: int,
                     events: list[TokenEvent]) -> None:
        new_full, delta = append_segment_text(self._committed_text, text)
        self._committed_text = new_full
        if delta:
            now = time.perf_counter() - self._t0
            if self.metrics.first_token_latency_ms is None:
                self.metrics.first_token_latency_ms = now * 1000.0
            events.append(TokenEvent(token_id="words", text=delta, emit_time_s=now,
                                     start_time_s=lo / 16000.0, end_time_s=hi / 16000.0,
                                     stability="committed"))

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
        if self._logit:
            self._commit_range_legacy(lo, hi, events)
            return
        # Text mode: decode with left pad for context, then keep only words
        # ending after the committed frontier (timestamp filter). This is
        # safe both when intra-commits advanced the frontier inside this
        # segment and when it sits at the previous segment end.
        frontier_before = self._decoded_up_to
        # Left-borrow ONLY on force-cut continuations (lo <= frontier: segment
        # continues mid-speech, head otherwise decodes context-free and
        # garbles — ctxborrow measurement, TV -1.8pts at >=1s borrow). For
        # VAD segments starting after silence (lo > frontier) do NOT borrow
        # across the frontier: importing the previous utterance's tail hurt
        # short-clip WER (+0.6-0.8pts pad ablation, clean 2.89->3.51).
        # Borrowed words are removed by _suffix_words (end<=frontier).
        if frontier_before >= lo:
            dlo = max(0, frontier_before - max(self.pad_samp, 16000))
        else:
            dlo = max(frontier_before, lo - self.pad_samp)
        dhi = min(self._samples_seen, hi + self.pad_samp)
        toks, tss, text, _lps = self._decode_range_words(dlo, dhi)
        if tss and len(tss) == len(toks):
            words = token_word_spans(toks, tss, dlo)
            keep = self._suffix_words(words, frontier_before)
            suffix = "".join(toks[keep[0]["tok0"]:]).strip() if keep else ""
        else:
            suffix = text.strip()
        self._decoded_up_to = max(self._decoded_up_to, hi)
        self._seg_start_samp = hi
        self._emit_commit(suffix, lo, hi, events)

    def _commit_range_legacy(self, lo: int, hi: int, events: list[TokenEvent]) -> None:
        # Pad clamped inside [decoded_up_to, samples_seen]: prevents
        # re-decoding the previous segment's tail (duplicate words) --
        # text-level decode of overlapping speech would emit them again.
        dlo = max(self._decoded_up_to, lo - self.pad_samp)
        dhi = min(self._samples_seen, hi + self.pad_samp)
        text = self._decode_range(dlo, dhi)
        self._decoded_up_to = max(self._decoded_up_to, hi)
        self._seg_start_samp = hi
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
            # Read start/len BEFORE pop() (sherpa clears samples on pop;
            # pop-then-read silently skipped every VAD segment).
            start = int(seg.start)
            end = start + len(seg.samples)
            self._vad.pop()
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
            "limitations": ["en_vad_segment: intra-segment LA-2 commits (guard %.2fs) + segment-final tail (latency ~= guard+step+decode)" % (self._intra_guard_samp / 16000.0),
                            "hard force-cut at max_seg_s on pause-free speech",
                            "tail-only provisionals between commits (replace-in-place snapshots)"],
        }

    @property
    def replay_ratio(self) -> float:
        a = self.metrics.audio_duration_s
        return self._decoded_s / a if a > 0 else 0.0

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:
        np = self._np
        arr = np.asarray(samples, dtype=np.float32)
        if len(arr) == 0:
            return []  # empty push: no-op (resample branch would raise on empty xp)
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
        try:
            self._drain_vad_segments(events)
            self._force_cut(events)
            self._maybe_provisional(events)
        finally:
            self._prune()  # even on decode failure: bounded buffers
        return events

    def finalize(self):
        from frost.engine import FinalResult

        if not self._finalized:
            self._finalized = True
            self._finalizing = True  # suppress provisional decodes during finalize
            # 660ms zero tail-pad before flush: TDT needs trailing silence
            # frames to flush final tokens (measured tail-word recovery).
            # BUT only when the tail still has speech energy (cut mid-word):
            # padding cleanly-ended audio makes TDT hallucinate filler words
            # ("Yeah."/"Uh" — measured Monsoon regression). RMS gate on the
            # last 100 ms decides.
            pad_n = 0
            if self._samples_seen >= 1600:
                tail = self._slice(self._samples_seen - 1600, self._samples_seen)
                rms = float(self._np.sqrt(self._np.mean(tail.astype(self._np.float64) ** 2))) if len(tail) else 0.0
            else:
                rms = 0.0
            if rms >= 0.01:
                pad_n = int(0.66 * 16000)
                self.push_audio(self._np.zeros(pad_n, dtype=self._np.float32), 16000)
            events: list[TokenEvent] = []
            self._vad.flush()
            self._drain_vad_segments(events)
            self._force_cut(events)
            if self._samples_seen - pad_n - self._decoded_up_to >= int(0.3 * 16000):
                self._commit_range(self._decoded_up_to, self._samples_seen - pad_n, events)
            self._prune()
            self.metrics.compute_time_s = time.perf_counter() - self._t0
        return FinalResult(self._committed_text, self._committed_text, self.mode, self.metrics)
