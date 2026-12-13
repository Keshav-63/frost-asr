"""Unified v2 streaming session (spec §4): grid windows + logit fusion +
decoder stack + frontier commits. Stitches on global frames, never text.

Pipeline per push_audio:
  append PCM -> decode every newly-complete grid window (raw mel slice ->
  normalise -> ORT logp -> LogitFuser) -> assemble active-region fused logp
  -> beam decode (provisional) + newest-window ghost -> frontier controller
  decides commit frame (right-context + 2-decode agreement + pause
  accelerator + logged force-commit) -> commit whole words only.

Committed text is append-only (Emitter assert). State is bounded: ring
buffer pruned to frontier - L_CTX - context; fuser pruned at frontier.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

from frost.frontend.normalise import RunningStats, normalize
from frost.frontend.raw_mel import logmel_slice
from frost.stream.emitter import Emitter
from frost.stream.frontier import FrontierConfig, FrontierController
from frost.types import StreamMetrics, TokenEvent
from frost.windows.fuse import LogitFuser
from frost.windows.grid import WindowGrid


class StreamSessionV2:
    mode = "stream_v2"

    def __init__(self, *, onnx_path: str, frontend_path: str, tokens_path: str,
                 window_s: float = 12.0, step_s: float = 1.28, l_ctx_s: float = 3.0,
                 norm_mode: str = "N0", fusion: str = "F0",
                 drop_frames: int = 16, full_frames: int = 32,
                 r_min_frames: int = 16, r_force_frames: int = 50,
                 pause_blank_frames: int = 6, pause_right_frames: int = 4,
                 force_after_s: float = 6.0,
                 beam_width: int = 16, lm_alpha: float = 0.0, lm=None,
                 provisional_step_s: float = 0.75, provisional_min_s: float = 0.6,
                 ws_boost: float | None = None,
                 blank_id: int | None = None, subsampling: int = 8,
                 threads: int = 1, telemetry_path: str | None = None) -> None:
        import numpy as np
        import torch

        self._np = np
        self._torch = torch
        torch.set_num_threads(threads)
        from frost.context_engine import _shared_resources

        self._fb, self._win, self._sess, self._tokens = _shared_resources(
            onnx_path, None, tokens_path, threads, frontend_path=frontend_path)
        self.blank = blank_id if blank_id is not None else len(self._tokens) - 1
        self.vocab = len(self._tokens)
        self.subsampling = subsampling
        self.frame_samples = 160 * subsampling
        self.frame_s = subsampling * 0.01
        self.grid = WindowGrid(window_s=window_s, step_s=step_s,
                               frame_samples=self.frame_samples)
        self.l_ctx_samp = int(l_ctx_s * 16000)
        self.norm_mode = norm_mode
        self._running: RunningStats | None = None
        self.fuser = LogitFuser(self.blank, self.vocab, method=fusion,
                                drop_frames=drop_frames, full_frames=full_frames)
        self.controller = FrontierController(FrontierConfig(
            r_min_frames=r_min_frames, r_force_frames=r_force_frames,
            pause_blank_frames=pause_blank_frames, pause_right_frames=pause_right_frames,
            force_after_s=force_after_s))
        self.emitter = Emitter()
        self.beam_width = beam_width
        self.lm_alpha = lm_alpha
        self.lm = lm
        self.ws_boost = ws_boost
        self._ws_paths = None
        if ws_boost is not None:
            from frost.decode.hotwords import TECH_PACK, hotword_paths

            self._ws_paths = hotword_paths(TECH_PACK, self._tokens)
        self._chunks: deque = deque()  # (start_samp, arr)
        self._wave_cache: np.ndarray | None = None
        self._samples_seen = 0
        self._next_start = 0
        self._prov_step_samp = int(provisional_step_s * 16000)
        self._prov_min_samp = int(provisional_min_s * 16000)
        self._next_ghost_at = self._prov_min_samp
        self._last_decoded_range: tuple[int, int] | None = None
        self._last_window_text = ""
        self._last_prov_text = ""
        self.metrics = StreamMetrics()
        self._t0 = time.perf_counter()
        self._finalized = False
        self._tele = None
        if telemetry_path:
            self._tele = open(telemetry_path, "a", encoding="utf-8")

    # -- buffer helpers ---------------------------------------------------
    def _wave(self) -> np.ndarray:
        if self._wave_cache is None:
            if self._chunks:
                self._wave_cache = self._np.concatenate([a for _, a in self._chunks])
            else:
                self._wave_cache = self._np.zeros(0, dtype=np.float32)
        return self._wave_cache

    def _buf_start(self) -> int:
        return self._chunks[0][0] if self._chunks else self._samples_seen

    def _prune(self) -> None:
        cut = max(0, self.controller.frontier * self.frame_samples
                  - self.l_ctx_samp - 400)
        while self._chunks and self._chunks[0][0] + len(self._chunks[0][1]) <= cut:
            self._chunks.popleft()
            self._wave_cache = None
        self.fuser.prune(self.controller.frontier)

    def _telemetry(self, **kw) -> None:
        if self._tele is not None:
            kw["t"] = round(time.perf_counter() - self._t0, 3)
            self._tele.write(json.dumps(kw) + "\n")
            self._tele.flush()

    # -- window decode ------------------------------------------------------
    def _decode_trailing_ghost(self) -> bool:
        """Decode the trailing partial window [fed-W, fed] (grid-aligned
        start) for ghost/provisional liveness before the first full grid
        window completes. Cost bounded by W; frames enter the fuser with
        normal edge weights (right-edge frames drop out of commits)."""
        if self._samples_seen < self._prov_min_samp or self._samples_seen < self._next_ghost_at:
            return False
        step = self.grid.step_samples
        # Cap ghost span at 6 s: display-only decode, cost-bounded duty cycle.
        start = max(0, self._samples_seen - int(6.0 * 16000))
        start = (start // step) * step
        end = self._samples_seen
        if end - start < 1600 or (start, end) == self._last_decoded_range:
            return False
        t0 = time.perf_counter()
        self._decode_window(start, end, final=False, add_to_fuser=False)
        dt = time.perf_counter() - t0
        nxt = max(self._prov_step_samp, int(2.0 * dt * 16000))
        self._next_ghost_at = self._samples_seen + min(nxt, int(4.0 * 16000))
        return True

    def _decode_window(self, start_samp: int, end_samp: int, final: bool,
                       add_to_fuser: bool = True) -> None:
        if add_to_fuser:
            self._last_decoded_range = (start_samp, end_samp)
        np, torch = self._np, self._torch
        wave = self._wave()
        buf_start = self._buf_start()
        mf0 = start_samp // 160
        mf1 = -(-end_samp // 160)  # ceil
        raw = logmel_slice(wave, buf_start, np.asarray(self._fb),
                           np.asarray(self._win), mf0, mf1)
        normed, self._running = normalize(raw, self.norm_mode, self._running)
        feed = {self._sess.get_inputs()[0].name: normed[None].astype(np.float32),
                self._sess.get_inputs()[1].name: np.array([mf1 - mf0], dtype=np.int64)}
        outs = self._sess.run(None, feed)
        logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"),
                   key=lambda o: o.size)[0].astype(np.float64)
        # log-softmax normalize (graph emits log-probs; defensive renormalize)
        m = logp.max(axis=-1, keepdims=True)
        logp = logp - (m + np.log(np.exp(logp - m).sum(axis=-1, keepdims=True)))
        start_enc = start_samp // self.frame_samples
        if add_to_fuser:
            self.fuser.add_window(logp, start_enc, final_partial=final)
        self._replayed_s = getattr(self, "_replayed_s", 0.0) + (end_samp - start_samp) / 16000.0
        self.metrics.reused_frames += (end_samp - start_samp)
        # ghost text from newest window alone (greedy collapse)
        ids = logp.argmax(-1).tolist()
        pieces, prev = [], None
        for i in ids:
            if i != prev and i != self.blank:
                pieces.append(self._tokens[int(i)])
            prev = i
        self._last_window_text = "".join(pieces).replace("▁", " ").strip()
        self._telemetry(event="window", start_samp=start_samp, end_samp=end_samp,
                        final=final, enc_frames=int(logp.shape[0]))

    def _decode_ready_windows(self, final: bool) -> list[int]:
        decoded_starts = []
        while self._next_start < self._samples_seen:
            ws = self._next_start
            we = ws + self.grid.window_samples
            if we <= self._samples_seen:
                self._decode_window(ws, we, final=False)
                decoded_starts.append(ws)
                self._next_start += self.grid.step_samples
            elif final:
                self._decode_window(ws, self._samples_seen, final=True)
                decoded_starts.append(ws)
                self._next_start += self.grid.step_samples
                break
            else:
                break
        return decoded_starts

    # -- active-region decode + commit --------------------------------------
    def _active_step(self, final: bool = False) -> list[TokenEvent]:
        from frost.decode.ctc_ws import greedy_word_spans, spot_hotwords
        from frost.decode.prefix_beam import decode_prefix, prefix_beam_search

        events: list[TokenEvent] = []
        emit_s = time.perf_counter() - self._t0
        # Ghost first: newest-window text displays even before any full grid
        # window has fused coverage (trailing ghost decodes are display-only
        # and never enter the fuser).
        if self._last_window_text and self._last_window_text != self._last_ghost:
            events.append(self.emitter.provisional(
                self._last_window_text, self.controller.frontier * self.frame_s,
                self._samples_seen / 16000.0, emit_s, ghost=True))
            self._last_ghost = self._last_window_text
        covered = self.fuser.covered_range()
        if covered is None:
            return events
        lo = self.controller.frontier
        hi = covered[1]
        if hi <= lo:
            return events
        fused = self.fuser.assemble(lo, hi)
        ids = fused.argmax(-1)
        words = greedy_word_spans(ids.tolist(), self._tokens, self.blank)
        for w in words:
            w["f0"] += lo
            w["f1"] += lo
        # blank runs (global frames) for pause accelerator
        runs, run_start = [], None
        for idx, tid in enumerate(ids.tolist()):
            g = lo + idx
            if tid == self.blank and run_start is None:
                run_start = g
            elif tid != self.blank and run_start is not None:
                runs.append((run_start, g))
                run_start = None
        if run_start is not None:
            runs.append((run_start, hi))
        self.controller.observe(words)
        now_audio = self._samples_seen / 16000.0
        f_frame, forced = self.controller.frontier_for(hi, words, runs, now_audio, self.frame_s)
        emit_s = time.perf_counter() - self._t0

        # provisional: active-region beam hypothesis (never committed)
        best, _ = prefix_beam_search(fused, self._tokens, self.blank,
                                     beam_width=self.beam_width,
                                     alpha=self.lm_alpha if self.lm is not None else 0.0,
                                     beta=0.0, lm=self.lm)
        prov_text = decode_prefix(best, self._tokens)
        if prov_text and prov_text != self._last_prov_text:
            events.append(self.emitter.provisional(prov_text, lo * self.frame_s,
                                                   hi * self.frame_s, emit_s))
            self._last_prov_text = prov_text

        # committable words (whole words ending <= frontier; never last word
        # unless final)
        committable = [w for w in words if final or (w["f1"] <= f_frame and w is not words[-1])]
        if final:
            committable = list(words)
        if committable:
            texts = [w["text"] for w in committable]
            if self._ws_paths:
                span_lo = committable[0]["f0"]
                sub_words = [dict(w, f0=w["f0"] - span_lo, f1=w["f1"] - span_lo)
                             for w in committable]
                texts, acc = spot_hotwords(fused[span_lo - lo:committable[-1]["f1"] - lo],
                                           sub_words, self._ws_paths, self.blank,
                                           boost=self.ws_boost, margin=0.0)
                if acc:
                    self._telemetry(event="hotword_accept", accepted=acc)
            ev = self.emitter.committed(texts, committable[0]["f0"] * self.frame_s,
                                        committable[-1]["f1"] * self.frame_s, emit_s)
            if ev is not None:
                events.append(ev)
            eff = committable[-1]["f1"] if committable else f_frame
            self.controller.note_commit(eff, now_audio, forced)
            self._telemetry(event="commit", frontier=eff, forced=forced,
                            words=len(committable))
        elif f_frame > self.controller.frontier:
            self.controller.frontier = f_frame
        return events

    _last_ghost = ""

    # -- public API ---------------------------------------------------------
    @property
    def committed_text(self) -> str:
        return self.emitter.committed_text

    @property
    def certificate(self) -> dict:
        return {
            "mode": self.mode,
            "encode_once": False,
            "exact_supported": False,
            "black_box_supported": True,
            "native_streaming_supported": False,
            "replayed_audio_s": getattr(self, "_replayed_s", 0.0),
            "window_s": self.grid.window_s, "step_s": self.grid.step_s,
            "norm_mode": self.norm_mode, "fusion": self.fuser.method,
            "drop_frames": self.fuser.drop, "full_frames": self.fuser.full,
            "forced_commits": self.controller.forced_count,
            "limitations": ["stream_v2: grid-window fusion + frontier commits; NOT encode-once",
                            "commit lag bounded by right guard + agreement + force timer (see frontier)"],
        }

    @property
    def replay_ratio(self) -> float:
        a = self.metrics.audio_duration_s
        return getattr(self, "_replayed_s", 0.0) / a if a > 0 else 0.0

    def push_audio(self, samples, sample_rate: int = 16000) -> list[TokenEvent]:
        np = self._np
        arr = np.asarray(samples, dtype=np.float32)
        if sample_rate != 16000:
            n_out = int(round(len(arr) * 16000 / sample_rate))
            idx = np.linspace(0, len(arr) - 1, n_out)
            arr = np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)
        self._chunks.append((self._samples_seen, arr))
        self._wave_cache = None
        self._samples_seen += len(arr)
        self.metrics.audio_duration_s += len(arr) / 16000.0
        self.metrics.new_frames += len(arr)
        events: list[TokenEvent] = []
        decoded = self._decode_ready_windows(final=False)
        ghosted = self._decode_trailing_ghost()
        if decoded or ghosted:
            events += self._active_step(final=False)
        self._prune()
        return events

    def finalize(self):
        from frost.engine import FinalResult

        if not self._finalized:
            self._finalized = True
            self._decode_ready_windows(final=True)
            self._active_step(final=True)
            self._prune()
            self.metrics.compute_time_s = time.perf_counter() - self._t0
            if self._tele is not None:
                self._tele.close()
                self._tele = None
        return FinalResult(self.emitter.committed_text, self.emitter.committed_text,
                           self.mode, self.metrics)
