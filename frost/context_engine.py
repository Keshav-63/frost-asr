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


def collapse_ids(ids257: list[int], tokens: list[str]) -> str:
    """CTC-collapse 257-class ids (0..255 tokens, 256 blank) to text."""
    pieces, prev = [], None
    for i in ids257:
        if i != prev and i != BLANK257:
            pieces.append(tokens[HINDI_OFFSET + i])
        prev = i
    return "".join(pieces).replace("▁", " ").strip()


def _load_frontend_tensors(nemo_path: str):
    import tarfile
    import tempfile

    import torch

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


class ContextWindowSession:
    mode = "context_window"

    def __init__(self, *, onnx_path: str, nemo_path: str, tokens_path: str,
                 window_s: float = 12.0, step_s: float = 2.0,
                 left_s: float = 2.0, right_s: float = 2.0,
                 norm_mode: str = "window", threads: int = 1) -> None:
        import numpy as np
        import onnxruntime as ort
        import torch

        self._np = np
        self._torch = torch
        from frost.nemo_conformer import mel_frontend

        self._mel_frontend = mel_frontend
        self._fb, self._win = _load_frontend_tensors(nemo_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(onnx_path, sess_options=so,
                                          providers=["CPUExecutionProvider"])
        self._tokens = [ln.split()[0] for ln in Path(tokens_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.window_s, self.step_s = window_s, step_s
        self.left_enc = int(left_s / 0.04)
        self.right_enc = int(right_s / 0.04)
        self.norm_mode = norm_mode
        self._chunks: list = []
        self._samples_seen = 0
        self._next_decode_at = int(step_s * 16000)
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
        """Decode waveform segment -> Hindi-masked argmax ids (257-class)."""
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
        hindi = logprobs[:, list(range(1536, 1792)) + [5632]]
        return hindi.argmax(-1).tolist()

    def _decode_step(self, final: bool = False) -> list[TokenEvent]:
        total_samples = self._samples_seen
        win_samples = int(self.window_s * 16000)
        start_sample = max(0, total_samples - win_samples)
        # align window start to step grid so enc-frame offsets stay exact
        step_samples = int(self.step_s * 16000)
        start_sample = (start_sample // step_samples) * step_samples if step_samples else start_sample
        ids = self._window_ids(start_sample, total_samples)
        start_enc = start_sample // 640  # 4 mel frames * 160 samples
        events: list[TokenEvent] = []
        now = time.perf_counter() - self._t0
        # commit zone — only from FULL windows (or final EOF window):
        # committing from short early windows commits garbage fragments
        # decoded with almost no context (observed live in demo).
        win_samples = int(self.window_s * 16000)
        full_window = final or (total_samples - start_sample >= win_samples - int(self.step_s * 16000))
        lo = self._next_frame if start_sample == 0 else max(self._next_frame, start_enc + self.left_enc)
        hi = start_enc + len(ids) if final else start_enc + len(ids) - self.right_enc
        if not full_window:
            hi = lo  # provisional only this step
        if hi > lo:
            for g in range(lo, min(hi, start_enc + len(ids))):
                self._committed_ids.append(ids[g - start_enc])
            self._next_frame = max(self._next_frame, min(hi, start_enc + len(ids)))
            new_text = collapse_ids(self._committed_ids, self._tokens)
            if new_text != self._committed_text:
                delta = new_text[len(self._committed_text):] if new_text.startswith(self._committed_text) else new_text
                self._committed_text = new_text
                if self.metrics.first_token_latency_ms is None:
                    self.metrics.first_token_latency_ms = now * 1000.0
                if delta:
                    events.append(TokenEvent(token_id="words", text=delta, emit_time_s=now,
                                             stability="committed"))
        # provisional: committed + latest tail beyond next_frame
        tail = ids[self._next_frame - start_enc:] if self._next_frame >= start_enc else ids
        prov_ids = self._committed_ids + list(tail)
        prov_text = collapse_ids(prov_ids, self._tokens)
        if prov_text and prov_text != self._committed_text:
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
            "left_s": self.left_enc * 0.04, "right_s": self.right_enc * 0.04,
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
        if self._samples_seen < self._next_decode_at:
            return []
        self._next_decode_at = self._samples_seen + int(self.step_s * 16000)
        return self._decode_step(final=False)

    def finalize(self):
        from frost.engine import FinalResult

        events = self._decode_step(final=True)
        self.metrics.compute_time_s = time.perf_counter() - self._t0
        return FinalResult(self._committed_text, self._committed_text, self.mode, self.metrics)
