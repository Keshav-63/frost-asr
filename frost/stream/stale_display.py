"""Stale-prefix provisional display decoder (display-only, never commits).

Re-encodes only the tail of the open segment and splices frozen encoder
frames from the previous provisional decode (freeze age + left context,
measured in swarm wave 7: ~4.5x faster late-segment provisionals at
+3..10 interim WER points vs full encode). Committed text always comes
from the main sherpa decode in EnglishVadSegmentSession; this class only
feeds the dim provisional line.

Protocol per call: transcript(audio_slice, abs_lo_samp) where audio_slice
starts at abs_lo_samp in the stream. Cache is keyed by abs_lo_samp (phase
aligned); a changed abs_lo resets the cache (full encode).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel

ENC_HOP_SAMP = 1280  # 8 mel frames x 160
BLANK_ID = 1024
N_DUR = 5  # joiner logits 1030 = 1025 token (incl blank) + 5 durations
DURATIONS = (0, 1, 2, 3, 4)  # TDT duration values by logit index
MAX_TOKENS_PER_FRAME = 5


class StalePrefixDisplay:
    def __init__(self, model_dir: str | Path | None = None, *, threads: int = 1,
                 freeze_age_s: float = 2.0, left_ctx_frames: int = 12,
                 encoder: str | Path | None = None, decoder: str | Path | None = None,
                 joiner: str | Path | None = None, tokens: str | Path | None = None) -> None:
        import onnxruntime as ort

        if model_dir is not None:
            d = Path(model_dir)
            encoder, decoder, joiner, tokens = \
                encoder or (d / "encoder.int8.onnx"), decoder or (d / "decoder.int8.onnx"), \
                joiner or (d / "joiner.int8.onnx"), tokens or (d / "tokens.txt")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        opts = {"sess_options": so, "providers": ["CPUExecutionProvider"]}
        self._enc = ort.InferenceSession(str(encoder), **opts)
        self._dec = ort.InferenceSession(str(decoder), **opts)
        self._join = ort.InferenceSession(str(joiner), **opts)
        self._enc_in = self._enc.get_inputs()[0].name
        self._enc_len = self._enc.get_inputs()[1].name
        self._dec_in = [(i.name) for i in self._dec.get_inputs()]
        self._join_in = [(i.name) for i in self._join.get_inputs()]
        self._tokens = [ln.split()[0] for ln in
                        Path(tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
        self._fb = librosa_fb(128)
        self._freeze_samp = int(freeze_age_s * 16000)
        self._lc = int(left_ctx_frames)
        self._cache_lo: int | None = None
        self._cache_enc: np.ndarray | None = None  # [T_enc, 1024] float32

    # -- encoder ------------------------------------------------------------
    def _encode(self, mel: np.ndarray) -> np.ndarray:
        """mel: (128, T) normalized -> enc frames (T_enc, 1024)."""
        outs = self._enc.run(None, {
            self._enc_in: mel[None].astype(np.float32),
            self._enc_len: np.array([mel.shape[1]], dtype=np.int64)})
        return outs[0][0].T.copy()  # [1,1024,T'] -> [T',1024]

    def _encode_spliced(self, mel_norm: np.ndarray, abs_lo: int) -> np.ndarray:
        n_enc = int(np.ceil(mel_norm.shape[1] / 8))
        freeze_idx = max(0, (mel_norm.shape[1] * 160 - self._freeze_samp) // ENC_HOP_SAMP)
        # enc frames fully older than freeze age are frozen from cache
        tail_start = max(0, freeze_idx - self._lc)
        if (self._cache_lo == abs_lo and self._cache_enc is not None
                and tail_start > 0 and len(self._cache_enc) >= tail_start):
            tail_mel = mel_norm[:, tail_start * 8:]
            enc_tail = self._encode(tail_mel)
            if len(enc_tail) > self._lc:
                enc = np.concatenate([self._cache_enc[:tail_start], enc_tail[self._lc:]])
            else:
                enc = self._cache_enc[:tail_start]
        else:
            enc = self._encode(mel_norm)
        # normalize length to expected (subsampling ceil)
        if len(enc) > n_enc:
            enc = enc[:n_enc]
        self._cache_lo = abs_lo
        self._cache_enc = enc
        return enc

    # -- TDT greedy loop ------------------------------------------------------
    def _run_decoder(self, token: int, states: list):
        feeds = {
            self._dec_in[0]: np.array([[token]], dtype=np.int32),
            self._dec_in[1]: np.array([1], dtype=np.int32),
        }
        for nm, st in zip(self._dec_in[2:], states):
            feeds[nm] = st
        outs = self._dec.run(None, feeds)
        return outs[0], [outs[2], outs[3]]

    def _decode_tdt(self, enc: np.ndarray) -> str:
        # Faithful port of sherpa DecodeOneTDT (greedy): single-token predictor
        # steps with LSTM state carried across steps; primed with blank.
        n_frames = len(enc)
        states = [np.zeros((2, 1, 640), dtype=np.float32),
                  np.zeros((2, 1, 640), dtype=np.float32)]
        dec_out, states = self._run_decoder(BLANK_ID, states)
        pieces: list[str] = []
        tokens_this_frame = 0
        t = 0
        while t < n_frames:
            enc_f = enc[t].reshape(1, 1024, 1).astype(np.float32)
            logits = self._join.run(None, {
                self._join_in[0]: enc_f, self._join_in[1]: dec_out})[0].ravel()
            y = int(np.argmax(logits[:1025]))
            skip = int(np.argmax(logits[1025:1030]))
            if y != BLANK_ID:
                pieces.append(self._tokens[y])
                dec_out, states = self._run_decoder(y, states)
                tokens_this_frame += 1
            if skip > 0:
                tokens_this_frame = 0
            if tokens_this_frame >= MAX_TOKENS_PER_FRAME:
                tokens_this_frame = 0
                skip = 1
            if y == BLANK_ID and skip == 0:
                tokens_this_frame = 0
                skip = 1
            t += skip
        return "".join(pieces).replace("▁", " ").strip()

    # -- public ---------------------------------------------------------------
    def transcript(self, audio: np.ndarray, abs_lo_samp: int) -> str:
        """Display text for audio slice starting at abs_lo_samp (16k float)."""
        if len(audio) < 1600:
            return ""
        # raw logmel (no norm), then per-feature pop norm over the slice —
        # same statistics sherpa applies per decode (agent protocol).
        raw = sherpa_logmel(np.asarray(audio, dtype=np.float32), fb=self._fb,
                            normalize="none")
        mean = raw.mean(axis=1, keepdims=True)
        var = raw.var(axis=1, keepdims=True)
        mel = ((raw - mean) / (np.sqrt(var) + 1e-5)).astype(np.float32)
        enc = self._encode_spliced(mel, abs_lo_samp)
        return self._decode_tdt(enc)

    def reset(self) -> None:
        self._cache_lo = None
        self._cache_enc = None
