"""FROST-ASR engine v1: one session API over honest execution modes.

Modes (see StreamabilityReport via ``session.certificate``):
  * ``native_streaming`` — sherpa-onnx OnlineRecognizer (transducer or
    Zipformer2-CTC). True incremental encode-once inside sherpa; FROST adds
    the provisional/committed emission gate. These models were trained for
    streaming; FROST does not claim to have converted them.
  * ``blackbox_window`` — IndicConformer offline sherpa export re-decoded on
    growing prefixes every `step_s`. NOT encode-once: replayed audio seconds
    are counted in metrics and surfaced in the certificate.

Heavy deps (numpy, sherpa_onnx) are imported lazily so this module imports
on a bare stdlib machine; constructing a sherpa backend without them fails
with a clear message.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from frost.emission import EvidenceGate
from frost.types import StreamMetrics, TokenEvent


@dataclass(frozen=True)
class FinalResult:
    text: str
    committed_text: str
    mode: str
    metrics: StreamMetrics


def _require_deps():
    try:
        import numpy as np
        import sherpa_onnx
    except ImportError as e:  # pragma: no cover - exercised on bare machines
        raise RuntimeError(
            "sherpa backend requires numpy + sherpa_onnx "
            "(run on the VM venv: ~/stt-research/venv)"
        ) from e
    return np, sherpa_onnx


def strip_lang_prefix(text: str, prefix: str) -> str:
    """Strip a leading language-tag token (e.g. Henil's ``hi>``) if present."""
    if prefix and text.startswith(prefix):
        return text[len(prefix):].strip()
    return text


def _resample16k(np, arr, sr: int):
    if sr == 16000:
        return arr
    n_out = int(round(len(arr) * 16000 / sr))
    idx = np.linspace(0, len(arr) - 1, n_out)
    return np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)


def adaptive_step_s(base_step_s: float, last_decode_s: float, max_step_s: float = 20.0) -> float:
    """Next windowed re-decode interval.

    Prefix re-decode cost grows with buffered audio; a fixed step falls
    behind real-time and queues unboundedly on long-form input (observed
    live: 5 s step on a 122 s buffer). Stretch the step to just above the
    last measured decode duration, clamped to [base_step_s, max_step_s].
    """
    if last_decode_s <= 0:
        return base_step_s
    return min(max_step_s, max(base_step_s, last_decode_s * 1.1))


class _BaseSession:
    mode = "unknown"

    def __init__(self, engine: "FrostASR") -> None:
        self._engine = engine
        self._gate = EvidenceGate(hold_words=engine.hold_words)
        self._metrics = StreamMetrics()
        self._t_start = time.perf_counter()
        self._event_seq = 0

    # -- events ---------------------------------------------------------
    def _events(self, gate_update, *, final: bool = False) -> list[TokenEvent]:
        now = time.perf_counter() - self._t_start
        out: list[TokenEvent] = []
        if gate_update.new_committed_text:
            out.append(TokenEvent(token_id="words", text=gate_update.new_committed_text,
                                  emit_time_s=now, stability="committed"))
            self._event_seq += 1
        if gate_update.provisional_text or final:
            out.append(TokenEvent(token_id="words", text=gate_update.provisional_text,
                                  emit_time_s=now, stability="provisional"))
            self._event_seq += 1
        return out

    @property
    def metrics(self) -> StreamMetrics:
        m = self._metrics
        m.compute_time_s = time.perf_counter() - self._t_start
        return m

    def _note_first(self) -> None:
        if self._metrics.first_token_latency_ms is None and self._gate.committed_text:
            self._metrics.first_token_latency_ms = (time.perf_counter() - self._t_start) * 1000.0

    @property
    def committed_text(self) -> str:
        return self._gate.committed_text

    @property
    def certificate(self) -> dict:
        return {
            "mode": self.mode,
            "encode_once": self.mode == "native_streaming",
            "exact_supported": False,
            "black_box_supported": self.mode == "blackbox_window",
            "native_streaming_supported": self.mode == "native_streaming",
            "replayed_audio_s": getattr(self, "_replayed_s", 0.0),
            "limitations": self._engine.limitations,
        }

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:  # pragma: no cover
        raise NotImplementedError

    def finalize(self) -> FinalResult:  # pragma: no cover
        raise NotImplementedError


class _NativeSession(_BaseSession):
    mode = "native_streaming"

    def __init__(self, engine: "FrostASR", rec) -> None:
        super().__init__(engine)
        self._rec = rec
        self._stream = rec.create_stream()
        self._last_text = ""

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:
        np, _ = _require_deps()
        arr = _resample16k(np, np.asarray(samples, dtype=np.float32), sample_rate)
        self._metrics.audio_duration_s += len(arr) / 16000.0
        self._metrics.new_frames += len(arr)
        self._stream.accept_waveform(16000, arr)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = strip_lang_prefix(
            self._rec.get_result_all(self._stream).text.replace("▁", " ").strip(),
            self._engine.lang_prefix)
        if text == self._last_text:
            return []
        self._last_text = text
        upd = self._gate.update(text)
        self._note_first()
        return self._events(upd)

    def finalize(self) -> FinalResult:
        np, _ = _require_deps()
        self._stream.accept_waveform(16000, np.zeros(int(0.5 * 16000), dtype=np.float32))
        if hasattr(self._stream, "input_finished"):
            self._stream.input_finished()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = strip_lang_prefix(
            self._rec.get_result_all(self._stream).text.replace("▁", " ").strip(),
            self._engine.lang_prefix)
        upd = self._gate.finalize(text)
        self._note_first()
        self._events(upd, final=True)
        return FinalResult(text, self.committed_text, self.mode, self.metrics)


class _WindowedSession(_BaseSession):
    mode = "blackbox_window"

    def __init__(self, engine: "FrostASR", rec) -> None:
        super().__init__(engine)
        self._rec = rec
        self._chunks: list = []
        self._samples_seen = 0
        # Don't gate on ultra-short prefixes: their decodes are unstable
        # fragments that poison agreement. First decode at min_prefix_s.
        self._next_decode_at = int(max(engine.step_s, engine.min_prefix_s) * 16000)
        self._replayed_s = 0.0
        self._last_hyp = ""
        self._last_decode_s = 0.0

    def _decode_buffer(self) -> str:
        np, _ = _require_deps()
        t0 = time.perf_counter()
        arr = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        self._replayed_s += len(arr) / 16000.0
        self._metrics.reused_frames += len(arr)
        stream = self._rec.create_stream()
        stream.accept_waveform(16000, arr)
        self._rec.decode_stream(stream)
        self._last_decode_s = time.perf_counter() - t0
        return stream.result.text.strip()

    @property
    def replay_ratio(self) -> float:
        a = self._metrics.audio_duration_s
        return self._replayed_s / a if a > 0 else 0.0

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:
        np, _ = _require_deps()
        arr = _resample16k(np, np.asarray(samples, dtype=np.float32), sample_rate)
        self._chunks.append(arr)
        self._samples_seen += len(arr)
        self._metrics.audio_duration_s += len(arr) / 16000.0
        self._metrics.new_frames += len(arr)
        if self._samples_seen < self._next_decode_at:
            return []
        step = adaptive_step_s(self._engine.step_s, self._last_decode_s, self._engine.max_step_s)
        self._next_decode_at = self._samples_seen + int(step * 16000)
        hyp = self._decode_buffer()
        if hyp == self._last_hyp:
            return []
        self._last_hyp = hyp
        upd = self._gate.update(hyp)
        self._note_first()
        return self._events(upd)

    def finalize(self) -> FinalResult:
        hyp = self._decode_buffer()
        upd = self._gate.finalize(hyp)
        self._note_first()
        self._events(upd, final=True)
        return FinalResult(hyp, self.committed_text, self.mode, self.metrics)


class FrostASR:
    """Engine factory. Construction loads the sherpa model immediately."""

    def __init__(self, *, kind: str, recognizer: Any, step_s: float = 2.0,
                 hold_words: int = 2, min_prefix_s: float = 0.0, max_step_s: float = 20.0,
                 limitations: list[str] | None = None, ctx_config: dict | None = None,
                 lang_prefix: str = "") -> None:
        self.kind = kind
        self._rec = recognizer
        self.step_s = step_s
        self.hold_words = hold_words
        self.min_prefix_s = min_prefix_s
        self.max_step_s = max_step_s
        self.limitations = limitations or []
        self._ctx = ctx_config or {}
        self.lang_prefix = lang_prefix

    # -- constructors ---------------------------------------------------
    @classmethod
    def from_sherpa_indic(cls, model: str, tokens: str, threads: int = 1,
                          step_s: float = 2.0, hold_words: int = 2,
                          min_prefix_s: float = 3.0, max_step_s: float = 20.0) -> "FrostASR":
        _, sherpa_onnx = _require_deps()
        rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model, tokens=tokens, num_threads=threads,
            decoding_method="greedy_search", provider="cpu")
        return cls(kind="indic-offline-windowed", recognizer=rec, step_s=step_s,
                   hold_words=hold_words, min_prefix_s=min_prefix_s, max_step_s=max_step_s,
                   limitations=["blackbox_window: growing-prefix re-decode, NOT encode-once",
                                "per_feature utterance normalisation inside offline export"])

    @classmethod
    def from_sherpa_transducer(cls, tokens: str, encoder: str, decoder: str, joiner: str,
                               threads: int = 1, hold_words: int = 2,
                               lang_prefix: str = "") -> "FrostASR":
        _, sherpa_onnx = _require_deps()
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens, encoder=encoder, decoder=decoder, joiner=joiner,
            num_threads=threads, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search")
        return cls(kind="sherpa-transducer-native", recognizer=rec, hold_words=hold_words,
                   lang_prefix=lang_prefix,
                   limitations=["native streaming model (not a FROST conversion)"])

    @classmethod
    def from_sherpa_zipformer2_ctc(cls, tokens: str, model: str,
                                   threads: int = 1, hold_words: int = 2) -> "FrostASR":
        _, sherpa_onnx = _require_deps()
        rec = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            tokens=tokens, model=model, num_threads=threads,
            sample_rate=16000, feature_dim=80, decoding_method="greedy_search")
        return cls(kind="sherpa-zipformer2ctc-native", recognizer=rec, hold_words=hold_words,
                   limitations=["native streaming model (not a FROST conversion)"])

    @classmethod
    def from_indic_context_window(cls, onnx_path: str, nemo_path: str, tokens_path: str,
                                  window_s: float = 12.0, step_s: float = 2.0,
                                  left_s: float = 2.0, right_s: float = 2.0,
                                  norm_mode: str = "window", threads: int = 1,
                                  frontend_path: str = None, offset: int = 1536,
                                  blank_local: int = 256, class_slice=None,
                                  subsampling: int = 4) -> "FrostASR":
        """Context-window commit engine (buffered overlap-and-commit).

        No training, no stale state: the unchanged offline graph re-decodes
        a sliding window; frames commit only with >=left_s left and
        >=right_s right context. See frost/context_engine.py.
        """
        return cls(kind="indic-context-window", recognizer=None, step_s=step_s,
                   limitations=["context_window: window/step x compute, NOT encode-once",
                                "commit latency ~= right_s + step_s + window decode"],
                   ctx_config=dict(onnx_path=onnx_path, nemo_path=nemo_path,
                                   tokens_path=tokens_path, window_s=window_s, step_s=step_s,
                                   left_s=left_s, right_s=right_s, norm_mode=norm_mode,
                                   threads=threads, frontend_path=frontend_path,
                                   offset=offset, blank_local=blank_local,
                                   class_slice=class_slice, subsampling=subsampling))

    @classmethod
    def from_indic_vad(cls, onnx_path: str, nemo_path: str, tokens_path: str,
                       vad_model_path: str, min_silence_s: float = 0.5,
                       min_speech_s: float = 0.3, pad_s: float = 0.4,
                       max_seg_s: float = 20.0, threads: int = 1) -> "FrostASR":
        """VAD-segment hybrid: decode whole silence-bounded segments with the
        unchanged offline Indic graph; commit at segment end. Measured
        long-form (121.7 s): WER 12.36% @ RTF 0.09 (pad 0.4) vs ctxwin
        19.1% @ 0.52; offline ref 9.98%."""
        return cls(kind="indic-vad-segment", recognizer=None,
                   limitations=["vad_segment: commit latency ~= segment length",
                                "hard force-cut at max_seg_s on pause-free speech"],
                   ctx_config=dict(onnx_path=onnx_path, nemo_path=nemo_path,
                                   tokens_path=tokens_path, vad_model_path=vad_model_path,
                                   min_silence_s=min_silence_s, min_speech_s=min_speech_s,
                                   pad_s=pad_s, max_seg_s=max_seg_s, threads=threads))

    @classmethod
    def from_en_vad(cls, model: str, tokens: str, vad_model_path: str,
                    threads: int = 1, threshold: float = 0.5,
                    min_silence_s: float = 0.5, min_speech_s: float = 0.3,
                    pad_s: float = 0.4, max_seg_s: float = 15.0,
                    intra_commit: bool = True, intra_guard_s: float = 1.28,
                    intra_min_seg_s: float = 6.0, intra_agree: int = 2) -> "FrostASR":
        """English VAD-segment session: sherpa OfflineRecognizer decode per
        completed Silero segment (text-level), immutable segment commits,
        plus gated intra-segment commits on long pause-free segments.
        Bounded decode cost (no growing-prefix lag)."""
        _, sherpa_onnx = _require_deps()
        rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=model, tokens=tokens, num_threads=threads,
            decoding_method="greedy_search", provider="cpu")
        return cls(kind="en-vad-segment", recognizer=rec,
                   limitations=["en_vad_segment: gated intra-segment LA-%d commits on >%.0fs segments + segment-final tail" % (intra_agree, intra_min_seg_s),
                                "hard force-cut at max_seg_s on pause-free speech",
                                "text-level sherpa decode per segment; tail-only provisionals"],
                   ctx_config=dict(vad_model_path=vad_model_path, threshold=threshold,
                                   min_silence_s=min_silence_s, min_speech_s=min_speech_s,
                                   pad_s=pad_s, max_seg_s=max_seg_s,
                                   intra_commit=intra_commit, intra_guard_s=intra_guard_s,
                                   intra_min_seg_s=intra_min_seg_s, intra_agree=intra_agree))

    @classmethod
    def _build_stale_display(cls, encoder, decoder, joiner, tokens):
        from frost.stream.stale_display import StalePrefixDisplay

        return StalePrefixDisplay(encoder=encoder, decoder=decoder,
                                  joiner=joiner, tokens=tokens, threads=1)

    @classmethod
    def from_en_vad_transducer(cls, encoder: str, decoder: str, joiner: str,
                               tokens: str, vad_model_path: str,
                               threads: int = 2, min_silence_s: float = 0.5,
                               pad_s: float = 0.4, max_seg_s: float = 20.0,
                               intra_commit: bool = True, intra_guard_s: float = 1.28,
                               intra_min_seg_s: float = 6.0, intra_agree: int = 2,
                               feature_dim: int = 128,
                               model_type: str = "nemo_transducer",
                               decoding_method: str = "greedy_search",
                               hotwords_file: str = "", hotwords_score: float = 1.5,
                               max_active_paths: int = 4,
                               prov_recognizer=None,
                               stale_display: bool = False) -> "FrostASR":
        """English VAD-segment session over an offline TRANSDUCER recognizer
        (e.g. Parakeet-TDT-0.6B-v2 sherpa int8): same Frost streaming
        semantics as from_en_vad (segment commits + gated intra-commits),
        acoustic model swapped. Runs fully local (laptop): the 0.6B int8
        encoder (~650 MB) does not fit the 842 MiB VM. Measured offline
        Monsoon x20 WER 6.80% (local laptop, results/parakeet06b_v2_local.json)."""
        _, sherpa_onnx = _require_deps()
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=encoder, decoder=decoder, joiner=joiner, tokens=tokens,
            num_threads=threads, decoding_method=decoding_method, provider="cpu",
            sample_rate=16000, feature_dim=feature_dim, model_type=model_type,
            hotwords_file=hotwords_file, hotwords_score=hotwords_score,
            max_active_paths=max_active_paths)
        return cls(kind="en-vad-segment-transducer", recognizer=rec,
                   limitations=["en_vad_segment transducer: gated intra-segment LA-%d commits on >%.0fs segments + segment-final tail" % (intra_agree, intra_min_seg_s),
                                "0.6B int8 local-only (does not fit 842MiB VM)",
                                "text-level sherpa decode per segment; tail-only provisionals"],
                   ctx_config=dict(vad_model_path=vad_model_path, threshold=0.5,
                                   min_silence_s=min_silence_s, pad_s=pad_s,
                                   max_seg_s=max_seg_s, intra_commit=intra_commit,
                                   intra_guard_s=intra_guard_s,
                                   intra_min_seg_s=intra_min_seg_s, intra_agree=intra_agree,
                                   prov_recognizer=prov_recognizer,
                                   stale_display=cls._build_stale_display(
                                       encoder, decoder, joiner, tokens) if stale_display else None))

    @classmethod
    def from_en_context_window(cls, onnx_path: str, frontend_path: str, tokens_path: str,
                               window_s: float = 12.0, step_s: float = 2.0,
                               left_s: float = 2.0, right_s: float = 2.0,
                               norm_mode: str = "window", threads: int = 1) -> "FrostASR":
        """English context-window session (frame-level ctxwin port).

        Frontend tensors come from an extracted artifact (e.g. Hindi .nemo
        fb/win — proven to reproduce the EN sherpa transcript exactly);
        EN graph: subsampling x8 (80 ms frames), blank=1024 (last class),
        offset 0 over the full 1025-class output. See P1 plan."""
        from frost.context_engine import EN_BLANK_LOCAL, EN_CLASS_SLICE, EN_OFFSET

        return cls(kind="en-context-window", recognizer=None, step_s=step_s,
                   limitations=["context_window: window/step x compute, NOT encode-once",
                                "commit latency ~= right_s + step_s + window decode"],
                   ctx_config=dict(onnx_path=onnx_path, nemo_path=None,
                                   frontend_path=frontend_path,
                                   tokens_path=tokens_path, window_s=window_s, step_s=step_s,
                                   left_s=left_s, right_s=right_s, norm_mode=norm_mode,
                                   threads=threads, offset=EN_OFFSET,
                                   blank_local=EN_BLANK_LOCAL,
                                   class_slice=EN_CLASS_SLICE, subsampling=8))

    @classmethod
    def from_en_stream_v2(cls, onnx_path: str, frontend_path: str, tokens_path: str,
                          window_s: float = 12.0, step_s: float = 1.28, l_ctx_s: float = 3.0,
                          norm_mode: str = "N0", fusion: str = "F0",
                          drop_frames: int = 16, full_frames: int = 32,
                          r_min_frames: int = 16, r_force_frames: int = 50,
                          pause_blank_frames: int = 6, pause_right_frames: int = 4,
                          force_after_s: float = 6.0, beam_width: int = 16,
                          lm_alpha: float = 0.0, ws_boost: float = 5.0,
                          threads: int = 1, telemetry_path: str = None) -> "FrostASR":
        """Unified v2 streaming session (English): grid windows + logit fusion
        + beam/WS decoder + frontier commits + ghost/provisional channels."""
        return cls(kind="en-stream-v2", recognizer=None, step_s=step_s,
                   limitations=["stream_v2: grid-window fusion + frontier commits; NOT encode-once",
                                "commit lag bounded by right guard + agreement + force timer"],
                   ctx_config=dict(onnx_path=onnx_path, frontend_path=frontend_path,
                                   tokens_path=tokens_path, window_s=window_s, step_s=step_s,
                                   l_ctx_s=l_ctx_s, norm_mode=norm_mode, fusion=fusion,
                                   drop_frames=drop_frames, full_frames=full_frames,
                                   r_min_frames=r_min_frames, r_force_frames=r_force_frames,
                                   pause_blank_frames=pause_blank_frames,
                                   pause_right_frames=pause_right_frames,
                                   force_after_s=force_after_s, beam_width=beam_width,
                                   lm_alpha=lm_alpha, ws_boost=ws_boost,
                                   threads=threads, telemetry_path=telemetry_path))

    @classmethod
    def from_hi_stream_v2(cls, onnx_path: str, frontend_path: str, tokens_path: str,
                          window_s: float = 12.0, step_s: float = 1.6, l_ctx_s: float = 3.0,
                          norm_mode: str = "N0", fusion: str = "F0",
                          drop_frames: int = 16, full_frames: int = 32,
                          r_min_frames: int = 32, r_force_frames: int = 100,
                          pause_blank_frames: int = 12, pause_right_frames: int = 8,
                          force_after_s: float = 6.0, beam_width: int = 16,
                          lm_alpha: float = 0.0, ws_boost: float = None,
                          threads: int = 1, telemetry_path: str = None) -> "FrostASR":
        """Hindi stream-v2 session: IndicConformer via shared ORT resources +
        frontend artifact; Hindi logit slice (offset 1536, blank local 256),
        subsampling x4 (40 ms frames). Frame counts double the EN defaults
        at equal seconds (r_min 32f=1.28s, pause 12f=0.48s)."""
        from frost.context_engine import BLANK257, HINDI_CLASS_SLICE, HINDI_OFFSET

        return cls(kind="hi-stream-v2", recognizer=None, step_s=step_s,
                   limitations=["stream_v2: grid-window fusion + frontier commits; NOT encode-once",
                                "commit lag bounded by right guard + agreement + force timer"],
                   ctx_config=dict(onnx_path=onnx_path, frontend_path=frontend_path,
                                   tokens_path=tokens_path, window_s=window_s, step_s=step_s,
                                   l_ctx_s=l_ctx_s, norm_mode=norm_mode, fusion=fusion,
                                   drop_frames=drop_frames, full_frames=full_frames,
                                   r_min_frames=r_min_frames, r_force_frames=r_force_frames,
                                   pause_blank_frames=pause_blank_frames,
                                   pause_right_frames=pause_right_frames,
                                   force_after_s=force_after_s, beam_width=beam_width,
                                   lm_alpha=lm_alpha, ws_boost=ws_boost,
                                   blank_id=5632, subsampling=4,
                                   threads=threads, telemetry_path=telemetry_path))

    @classmethod
    def from_en_vad_logit(cls, onnx_path: str, frontend_path: str, tokens_path: str,
                          vad_model_path: str, threads: int = 1, threshold: float = 0.5,
                          min_silence_s: float = 0.5, min_speech_s: float = 0.3,
                          pad_s: float = 0.4, max_seg_s: float = 15.0,
                          ws_boost: float = 5.0, beam_width: int = 16) -> "FrostASR":
        """English VAD session with logit-level decode (beam + CTC-WS spotter
        per segment) instead of sherpa text decode. Decoder stack drop-in
        from P2/B0b; commits remain segment-final whole decodes."""
        return cls(kind="en-vad-logit", recognizer=None,
                   limitations=["en_vad_logit: commit at segment end (latency ~= segment length)",
                                "hard force-cut at max_seg_s on pause-free speech",
                                "logit beam+WS decode per segment"],
                   ctx_config=dict(recognizer=None, vad_model_path=vad_model_path,
                                   threshold=threshold, min_silence_s=min_silence_s,
                                   min_speech_s=min_speech_s, pad_s=pad_s,
                                   max_seg_s=max_seg_s, onnx_path=onnx_path,
                                   frontend_path=frontend_path, tokens_path=tokens_path,
                                   ws_boost=ws_boost, beam_width=beam_width, threads=threads))

    def create_session(self):
        if self.kind == "en-vad-logit":
            from frost.vad_engine import EnglishVadSegmentSession

            return EnglishVadSegmentSession(**self._ctx)
        if self.kind == "hi-stream-v2":
            from frost.stream.session_v2 import StreamSessionV2

            return StreamSessionV2(**self._ctx)
        if self.kind == "en-stream-v2":
            from frost.stream.session_v2 import StreamSessionV2

            return StreamSessionV2(**self._ctx)
        if self.kind == "en-context-window":
            from frost.context_engine import ContextWindowSession

            return ContextWindowSession(**self._ctx)
        if self.kind in ("en-vad-segment", "en-vad-segment-transducer"):
            from frost.vad_engine import EnglishVadSegmentSession

            return EnglishVadSegmentSession(self._rec, **self._ctx)
        if self.kind == "indic-vad-segment":
            from frost.vad_engine import VadSegmentSession

            return VadSegmentSession(**self._ctx)
        if self.kind == "indic-context-window":
            from frost.context_engine import ContextWindowSession

            return ContextWindowSession(**self._ctx)
        if self.kind == "indic-offline-windowed":
            return _WindowedSession(self, self._rec)
        return _NativeSession(self, self._rec)
