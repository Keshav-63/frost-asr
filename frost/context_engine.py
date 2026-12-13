"""Context-window commit session for IndicConformer (no training, no stale state).

Algorithm (buffered overlap-and-commit, cf. Stateful Conformer buffered
streaming + Mas-Molla et al. emission policies):
  * Audio is buffered; every `step_s` a window of the last `window_s`
    seconds is decoded by the unchanged offline sherpa graph.
  * Encoder frame g is COMMITTED only when the current window gives it
    >= left_s of left context and >= right_s of right context (waived at
    stream start/end). Each frame is decoded many times but committed once.
  * Provisional text = collapse(committed ids + latest window tail ids).

Accuracy comes from delayed commitment with genuine bidirectional context
at commit time — not from state reuse. Compute multiplier ≈ window/step
(accounted in metrics.replayed_audio_s / certificate). Latency ≈ right_s
+ step + one window decode.

Deps (numpy/torch/soundfile/onnxruntime) are VM-side and imported lazily;
`collapse_ids` is pure python and unit-tested locally.
"""

from __future__ import annotations

import time
from pathlib import Path

from frost.types import StreamMetrics, TokenEvent

HINDI_OFFSET = 1536
BLANK257 = 256
HINDI_CLASS_SLICE = tuple(range(1536, 1792)) + (5632,)
EN_OFFSET = 0
EN_BLANK_LOCAL = 1024
EN_CLASS_SLICE = tuple(range(1025))


def enc_frame_s(subsampling: int) -> float:
    return subsampling * 0.01


def samples_per_enc_frame(subsampling: int) -> int:
    return 160 * subsampling


def enc_frames(seconds: float, subsampling: int) -> int:
    return int(seconds / enc_frame_s(subsampling))


def collapse_ids(ids257: list[int], tokens: list[str], *, offset: int = HINDI_OFFSET,
                 blank: int = BLANK257) -> str:
    """CTC-collapse local ids (0..N-2 tokens, N-1 blank) to text."""
    pieces, prev = [], None
    for i in ids257:
        if i != prev and i != blank:
            pieces.append(tokens[offset + i])
        prev = i
    return "".join(pieces).replace("▁", " ").strip()


def _load_frontend_tensors(nemo_path: str | None = None, frontend_path: str | None = None):
    import torch

    if frontend_path is not None:
        sd = torch.load(frontend_path, map_location="cpu", weights_only=True)
        fb = sd["preprocessor.featurizer.fb"].float().clone()
        win = sd["preprocessor.featurizer.window"].float().clone()
        del sd
        return fb, win
    if nemo_path is None:
        raise ValueError("exactly one of nemo_path / frontend_path required")
    import tarfile
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "model_weights.ckpt"
        with tarfile.open(nemo_path) as tar:
            m = next(x for x in tar.getmembers() if x.name.endswith("model_weights.ckpt"))
            f = tar.extractfile(m)
            with ckpt.open("wb") as out:
                while True:
                    c = f.read(1 << 20)
                    if not c:
                        break
                    out.write(c)
        sd = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=True)
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    win = sd["preprocessor.featurizer.window"].float().clone()
    del sd
    return fb, win


_RESOURCE_CACHE: dict = {}


def _shared_resources(onnx_path: str, nemo_path: str | None, tokens_path: str, threads: int = 1,
                      *, frontend_path: str | None = None):
    """Process-wide cache for frontend tensors + ORT session + tokens.

    Session creation previously re-extracted the 523 MB .nemo frontend
    (~14 s) and rebuilt the ORT session per session — catastrophic in
    benches creating a session per clip. Resources are read-only during
    inference (ORT sess.run is thread-safe), so sharing is safe.
    """
    if (nemo_path is None) == (frontend_path is None):
        raise ValueError("exactly one of nemo_path / frontend_path required")
    key = (onnx_path, "pt" if frontend_path else "nemo", frontend_path or nemo_path, tokens_path, threads)
    if key not in _RESOURCE_CACHE:
        import onnxruntime as ort

        fb, win = _load_frontend_tensors(nemo_path=nemo_path, frontend_path=frontend_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(onnx_path, sess_options=so,
                                    providers=["CPUExecutionProvider"])
        tokens = [ln.split()[0] for ln in Path(tokens_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        _RESOURCE_CACHE[key] = (fb, win, sess, tokens)
    return _RESOURCE_CACHE[key]


class ContextWindowSession:
    mode = "context_window"

    def __init__(self, *, onnx_path: str, nemo_path: str | None = None, tokens_path: str,
                 window_s: float = 12.0, step_s: float = 2.0,
                 left_s: float = 2.0, right_s: float = 2.0,
                 norm_mode: str = "window", threads: int = 1,
                 frontend_path: str | None = None, offset: int = HINDI_OFFSET,
                 blank_local: int = BLANK257, class_slice=None,
                 subsampling: int = 4) -> None:
        import numpy as np
        import onnxruntime as ort
        import torch

        self._np = np
        self._torch = torch
        torch.set_num_threads(threads)  # match evaluator; avoid HT oversubscription thrash
        from frost.nemo_conformer import mel_frontend

        self._mel_frontend = mel_frontend
        if class_slice is None:
            class_slice = HINDI_CLASS_SLICE
        if subsampling <= 0 or blank_local != len(class_slice) - 1:
            raise ValueError("blank_local must be last index of class_slice; subsampling must be > 0")
        if int(step_s * 16000) % samples_per_enc_frame(subsampling) or \
                int(window_s * 16000) % samples_per_enc_frame(subsampling):
            raise ValueError("window_s/step_s must align to the encoder frame grid "
                             "(multiples of frame_s seconds)")
        self.offset = offset
        self.blank_local = blank_local
        self._class_idx = list(class_slice)
        self.subsampling = subsampling
        self.frame_s = enc_frame_s(subsampling)
        self.samples_per_frame = samples_per_enc_frame(subsampling)
        self._fb, self._win, self._sess, self._tokens = _shared_resources(
            onnx_path, nemo_path, tokens_path, threads, frontend_path=frontend_path)
        self.window_s, self.step_s = window_s, step_s
        self.left_enc = enc_frames(left_s, subsampling)
        self.right_enc = enc_frames(right_s, subsampling)
        self.norm_mode = norm_mode
        self._chunks: list = []
        self._samples_seen = 0
        self._next_window_start = 0  # sample offset of next grid window
        self._last_ids: list[int] = []
        self._last_start_enc = 0
        self._committed_ids: list[int] = []
        self._next_frame = 0
        self._committed_text = ""
        self._replayed_s = 0.0
        self._frozen_stats = None
        self.metrics = StreamMetrics()
        self._t0 = time.perf_counter()
        self._last_tail_ids: list[int] = []

    # -- internals --------------------------------------------------------
    def _window_ids(self, start_sample: int, end_sample: int) -> list[int]:
        """Decode waveform segment -> class-sliced argmax ids (local indices)."""
        np, torch = self._np, self._torch
        seg = np.concatenate(self._chunks)[start_sample:end_sample]
        self._replayed_s += len(seg) / 16000.0
        self.metrics.reused_frames += len(seg)
        wave = torch.from_numpy(np.asarray(seg, dtype=np.float32))
        with torch.no_grad():
            if self.norm_mode == "window":
                mel = self._mel_frontend(wave, self._fb, self._win, normalize="per_feature")
            elif self.norm_mode == "frozen2s":
                raw = self._mel_frontend(wave, self._fb, self._win, normalize="none")
                if self._frozen_stats is None:
                    s0 = raw[:, :200]
                    self._frozen_stats = (s0.mean(dim=1, keepdim=True),
                                          s0.std(dim=1, keepdim=True).clamp(min=1e-5))
                mu, sd_ = self._frozen_stats
                mel = (raw - mu) / sd_
            else:
                raise ValueError(f"engine norm_mode={self.norm_mode} (global is experiment-only)")
        feed = {self._sess.get_inputs()[0].name: mel.numpy()[None].astype(np.float32),
                self._sess.get_inputs()[1].name: np.array([mel.shape[1]], dtype=np.int64)}
        outs = self._sess.run(None, feed)
        logprobs = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"),
                       key=lambda o: o.size)[0]
        sliced = logprobs[:, self._class_idx]
        return sliced.argmax(-1).tolist()

    def _decode_window(self, start_sample: int, final: bool) -> list[TokenEvent]:
        """Decode one grid window [start, start+window) and commit its zone.

        Mirrors the evaluator (indic_context_commit.run_utt): windows on a
        fixed step grid, commit zone guarded left/right (waived at stream
        start / EOF window). Previous session decoded growing-prefix windows
        every step — O(n^2) decode work, ~15x slower than evaluator.
        """
        win_samples = int(self.window_s * 16000)
        end_sample = min(start_sample + win_samples, self._samples_seen)
        ids = self._window_ids(start_sample, end_sample)
        self._last_ids = ids
        start_enc = start_sample // self.samples_per_frame
        self._last_start_enc = start_enc
        events: list[TokenEvent] = []
        now = time.perf_counter() - self._t0
        lo = self._next_frame if start_sample == 0 else max(self._next_frame, start_enc + self.left_enc)
        hi = start_enc + len(ids) if final else start_enc + len(ids) - self.right_enc
        if hi > lo:
            for g in range(lo, min(hi, start_enc + len(ids))):
                self._committed_ids.append(ids[g - start_enc])
            self._next_frame = max(self._next_frame, min(hi, start_enc + len(ids)))
            new_text = collapse_ids(self._committed_ids, self._tokens,
                                    offset=self.offset, blank=self.blank_local)
            if new_text != self._committed_text:
                delta = new_text[len(self._committed_text):] if new_text.startswith(self._committed_text) else new_text
                self._committed_text = new_text
                if self.metrics.first_token_latency_ms is None:
                    self.metrics.first_token_latency_ms = now * 1000.0
                if delta:
                    events.append(TokenEvent(token_id="words", text=delta, emit_time_s=now,
                                             stability="committed"))
        return events

    def _decode_step(self, final: bool = False) -> list[TokenEvent]:
        events: list[TokenEvent] = []
        win_samples = int(self.window_s * 16000)
        step_samples = int(self.step_s * 16000)
        while self._next_window_start < self._samples_seen:
            ws = self._next_window_start
            we = ws + win_samples
            if we <= self._samples_seen:
                events += self._decode_window(ws, final=False)
                self._next_window_start += step_samples
            elif final:
                events += self._decode_window(ws, final=True)
                self._next_window_start += step_samples
                break  # EOF window reached; evaluator breaks here too
            else:
                break  # partial window not yet fed; wait for more audio
        # provisional: committed + latest window tail beyond next_frame
        if self._last_ids:
            start_enc = self._last_start_enc
            tail = self._last_ids[self._next_frame - start_enc:] if self._next_frame >= start_enc else self._last_ids
            prov_ids = self._committed_ids + list(tail)
            prov_text = collapse_ids(prov_ids, self._tokens,
                                     offset=self.offset, blank=self.blank_local)
            if prov_text and prov_text != self._committed_text:
                now = time.perf_counter() - self._t0
                events.append(TokenEvent(token_id="words", text=prov_text[len(self._committed_text):]
                                         if prov_text.startswith(self._committed_text) else prov_text,
                                         emit_time_s=now, stability="provisional"))
        return events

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
            "replayed_audio_s": self._replayed_s,
            "window_s": self.window_s, "step_s": self.step_s,
            "left_s": self.left_enc * self.frame_s, "right_s": self.right_enc * self.frame_s,
            "subsampling": self.subsampling, "frame_s": self.frame_s, "offset": self.offset,
            "limitations": ["context_window: bounded-window re-decode, NOT encode-once",
                            "commit latency ~= right_s + step_s + window decode"],
        }

    @property
    def replay_ratio(self) -> float:
        a = self.metrics.audio_duration_s
        return self._replayed_s / a if a > 0 else 0.0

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
        # Grid windows decode only once fully fed (or at finalize); the
        # step cadence is inherent in the grid. No partial-window decodes.
        return self._decode_step(final=False)

    def finalize(self):
        from frost.engine import FinalResult

        events = self._decode_step(final=True)
        self.metrics.compute_time_s = time.perf_counter() - self._t0
        return FinalResult(self._committed_text, self._committed_text, self.mode, self.metrics)
