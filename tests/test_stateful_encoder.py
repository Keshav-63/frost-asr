"""Tests for the opt-in state-cached streaming Parakeet encoder module.

Fast tests (frontend / normalizers / mask) need only numpy + sherpa_mel.
Model tests build the patched encoder in memory from
``models-native/parakeet06b-v2`` (skipped when the model files are absent) and
use the golden single-shot reference in ``tests/data/stateful_golden.npz``,
which was generated from the *original* ``encoder.int8.onnx`` on the first
2.0 s of ``testing_video_english_16k.wav`` (audio, mel_norm, encoder frames,
greedy TDT text).  The fixed default U24 (Q=16, A=24, L=128 left window, W=128
bounded KV cache) is additionally checked against an unbounded-cache reference
on 18 s of that wav (sliced vs unsliced frames/tokens/transcript).
"""
from __future__ import annotations

import gc
import sys
import unittest
import warnings
import wave
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import stateful_encoder as se  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "stateful_golden.npz"
WAV = ROOT / "testing_video_english_16k.wav"
MODEL_DIR = se.default_model_dir()
MODEL_OK = all((MODEL_DIR / f).exists() for f in
               ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"))


def _read_wav(path: Path, n_samples: int | None = None) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 (first channel); mirrors the CLI's scaling."""
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2
        ch = w.getnchannels()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    x = raw.reshape(-1, ch)[:, 0] if ch > 1 else raw
    return x if n_samples is None else x[:n_samples]


def _run_chunks(session: se.StatefulParakeetSession, audio: np.ndarray, sizes):
    """Feed audio in repeating chunk sizes, then finish; returns (chunks, tokens)."""
    chunks, tokens = [], []
    pos, i = 0, 0
    while pos < len(audio):
        n = sizes[i % len(sizes)]
        res = session.feed_audio(audio[pos:pos + n])
        chunks.extend(res.chunks)
        tokens.extend(res.tokens)
        pos += n
        i += 1
    res = session.finish()
    chunks.extend(res.chunks)
    tokens.extend(res.tokens)
    return chunks, tokens


def _concat_frames(chunks) -> np.ndarray:
    return np.concatenate([c.frames for c in chunks], axis=0) if chunks else np.zeros((0, 1024), np.float32)


# ===========================================================================
# Fast tests (no model)
# ===========================================================================
class TestFrontendNormalizersMask(unittest.TestCase):
    def test_configs(self):
        u24 = se.get_stream_config("u24")
        self.assertIs(u24, se.STREAM_CONFIGS["U24"])
        # fixed default: Q=16 core, A=24 lookahead, L=128 left window, W=128 bounded KV cache
        self.assertEqual((u24.core_q, u24.lookahead, u24.left_cache, u24.left_window, u24.cache_window),
                         (16, 24, 128, 128, 128))
        self.assertEqual((u24.mask_mode, u24.hide_lookahead_keys, u24.experimental),
                         ("chunk_full", False, False))
        u16 = se.get_stream_config("U16")
        self.assertEqual((u16.core_q, u16.lookahead), (16, 16))
        self.assertTrue(u16.experimental)
        self.assertIn("unreliable", u16.notes)
        self.assertEqual(se.DEFAULT_CONFIG, "U24")
        self.assertEqual(se.DEFAULT_NORMALIZER, "running")
        self.assertEqual((se.DEFAULT_LEFT_WINDOW, se.DEFAULT_CACHE_WINDOW, se.MIN_SAFE_LOOKAHEAD), (128, 128, 20))
        with self.assertRaises(ValueError):
            se.get_stream_config("Q8U8")

    def test_make_attn_mask_chunk_full(self):
        # cache_len=8, left_cache=3, T_new=4: cached keys 5..7 and all current keys 8..11 allowed
        m = se.make_attn_mask(4, 8, 3, "chunk_full")
        self.assertEqual(m.shape, (1, 1, 4, 12))
        self.assertEqual(m.dtype, np.bool_)
        allow = ~m[0, 0]
        self.assertTrue(allow[:, :5].sum() == 0)       # keys 0..4 masked (older than left_cache)
        self.assertTrue(allow[:, 5:].all())            # keys 5..11 allowed for every query
        # left_cache None/-1 -> nothing masked
        self.assertFalse(se.make_attn_mask(4, 8, -1, "chunk_full").any())
        self.assertFalse(se.make_attn_mask(4, 0, 128, "chunk_full").any())
        # default L is the fixed 128-frame window: with 200 cached frames keys 0..71 are masked
        m = ~se.make_attn_mask(4, 200)[0, 0]
        self.assertEqual(m.shape, (4, 204))
        self.assertFalse(m[:, :72].any())
        self.assertTrue(m[:, 72:204].all())

    def test_make_attn_mask_sliding(self):
        m = ~se.make_attn_mask(3, 4, 2, "sliding")[0, 0]
        # queries q=4,5,6 -> keys [2,4], [3,5], [4,6]
        self.assertEqual(np.flatnonzero(m[0]).tolist(), [2, 3, 4])
        self.assertEqual(np.flatnonzero(m[1]).tolist(), [3, 4, 5])
        self.assertEqual(np.flatnonzero(m[2]).tolist(), [4, 5, 6])

    def test_incremental_logmel_matches_offline_bit_exact(self):
        rng = np.random.default_rng(0)
        audio = _read_wav(WAV, 24000) if WAV.exists() else rng.normal(0, 0.1, 24000).astype(np.float32)
        raw_off = se.raw_logmel_offline(audio)
        self.assertEqual(raw_off.shape, (128, len(audio) // 160 + 1))
        mel = se.StreamingLogMel()
        outs, pos = [], 0
        while pos < len(audio):
            n = int(rng.integers(1, 700))
            outs.append(mel.process(audio[pos:pos + n]))
            pos += n
        outs.append(mel.flush())
        raw_inc = np.concatenate(outs, axis=1)
        self.assertEqual(raw_inc.shape, raw_off.shape)
        self.assertTrue(np.array_equal(raw_inc, raw_off), f"max diff {np.abs(raw_inc - raw_off).max()}")
        # one-sample-at-a-time feeding also matches (pre-emphasis carry across calls)
        mel = se.StreamingLogMel()
        outs = [o for i in range(3200) if (o := mel.process(audio[i:i + 1])).shape[1]]
        outs.append(mel.flush())
        raw_one = np.concatenate(outs, axis=1)
        raw_short = se.raw_logmel_offline(audio[:3200])
        self.assertEqual(raw_one.shape, raw_short.shape)
        self.assertTrue(np.array_equal(raw_one, raw_short))
        # empty audio: offline yields 1 zero-padded frame; streaming flush matches
        mel = se.StreamingLogMel()
        self.assertEqual(mel.process(np.zeros(0, np.float32)).shape, (128, 0))
        flushed = mel.flush()
        self.assertEqual(flushed.shape, (128, 1))
        self.assertTrue(np.array_equal(flushed, se.raw_logmel_offline(np.zeros(0, np.float32))))
        self.assertEqual(mel.flush().shape, (128, 0))   # idempotent
        with self.assertRaises(RuntimeError):
            mel.process(np.zeros(160, np.float32))

    def test_running_normalizer_causal_and_chunk_invariant(self):
        rng = np.random.default_rng(1)
        raw = rng.normal(size=(128, 31)).astype(np.float32)
        a = se.RunningNormalizer().update(raw)
        r2 = se.RunningNormalizer()
        b = np.concatenate([r2.update(raw[:, i:i + 1]) for i in range(raw.shape[1])], axis=1)
        r3 = se.RunningNormalizer()
        c = np.concatenate([r3.update(raw[:, :5]), r3.update(raw[:, 5:6]), r3.update(raw[:, 6:])], axis=1)
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(a, c))
        # inclusive Welford: first frame normalizes to 0; final stats match numpy population stats
        self.assertTrue(np.array_equal(a[:, 0], np.zeros(128, np.float32)))
        mean = raw.astype(np.float64).mean(axis=1)
        var = raw.astype(np.float64).var(axis=1)
        expected_last = (raw[:, -1].astype(np.float64) - mean) / (np.sqrt(var) + 1e-5)
        np.testing.assert_allclose(a[:, -1], expected_last, atol=1e-5)
        self.assertEqual(r2.count, 31)
        np.testing.assert_allclose(r3.mean, mean, atol=1e-10)
        # causality: changing future frames does not change earlier outputs
        raw2 = raw.copy()
        raw2[:, 11:] += 100.0
        d = se.RunningNormalizer().update(raw2)
        self.assertTrue(np.array_equal(d[:, :11], a[:, :11]))
        np.testing.assert_allclose(se.RunningNormalizer(eps=1e-5).update(raw[:, :1])[:, 0], 0.0, atol=1e-12)

    def test_utterance_normalizer_and_mel_frontend(self):
        rng = np.random.default_rng(2)
        raw = rng.normal(size=(128, 19)).astype(np.float32)
        u = se.UtteranceNormalizer()
        self.assertFalse(u.causal)
        with self.assertRaises(RuntimeError):
            u.update(raw)
        np.testing.assert_array_equal(u.transform(raw), se.normalize_utterance_raw(raw))
        audio = rng.normal(0, 0.05, 4800).astype(np.float32)
        np.testing.assert_array_equal(se.mel_frontend(audio), se.normalize_utterance_raw(se.raw_logmel_offline(audio)))
        self.assertEqual(se.mel_frontend(audio).dtype, np.float32)

    def test_make_normalizer(self):
        self.assertIsInstance(se.make_normalizer("running"), se.RunningNormalizer)
        self.assertIsInstance(se.make_normalizer("utterance"), se.UtteranceNormalizer)
        custom = se.RunningNormalizer(eps=1e-3)
        self.assertIs(se.make_normalizer(custom), custom)
        with self.assertRaises(ValueError):
            se.make_normalizer("nope")
        with self.assertRaises(TypeError):
            se.make_normalizer(object())


# ===========================================================================
# Collapse detector rule tests (pure state machine, synthetic chunk sequence)
# ===========================================================================
def _det_chunk(idx: int, n_tokens: int, raw_mel_max, core: int = 16) -> se.ChunkResult:
    """Synthetic ChunkResult carrying only the signals the detector reads."""
    return se.ChunkResult(
        chunk=idx, frames=np.zeros((core, 1024), dtype=np.float32), core=core, T_new=core,
        sub_start=0 if idx == 0 else 1, cache_len_before=0, cache_len_after=core,
        pos_core=8 * idx * core, T_total=core, window_start_mel=0, window_end_mel=core,
        window_mel=core, audio_ready_s=0.0, masked_frac=0.0, enc_s=0.0, tokens=[object()] * n_tokens,
        emitted_before=idx * core, emitted_after=(idx + 1) * core, raw_mel_max=raw_mel_max,
        tokens_cumulative=0)


def _simulate_detector(chunks, cfg=None):
    """Feed synthetic chunks through the detector; returns (first_alert_or_None, detector)."""
    det = se.CollapseDetector(cfg)
    online = [det.update(ch) for ch in chunks]
    first = next((a for a in online if a is not None), None)
    if first is None:
        first = det.finish(chunks)
    return first, det


class TestCollapseDetector(unittest.TestCase):
    def test_defaults(self):
        cfg = se.DetectorConfig()
        self.assertEqual((cfg.gate_raw_mel_max, cfg.min_prior_tokens, cfg.zero_run_k), (-12.0, 3, 2))
        self.assertEqual((cfg.fin_w, cfg.fin_min_speech_s, cfg.fin_rate), (4, 2.0, 0.3))
        self.assertEqual((se.GATE_RAW_MEL_MAX, se.MIN_PRIOR_TOKENS, se.ZERO_RUN_K), (-12.0, 3, 2))
        self.assertEqual((se.FIN_W, se.FIN_MIN_SPEECH_S, se.FIN_RATE), (4, 2.0, 0.3))
        # ChunkResult accessors used by the detector
        ch = _det_chunk(2, 0, -0.5)
        self.assertEqual((ch.tokens_emitted, ch.zero_token, ch.speech_active), (0, True, True))
        self.assertAlmostEqual(ch.core_start_s, 2 * 1.28, places=9)
        self.assertAlmostEqual(ch.core_end_s, 3 * 1.28, places=9)
        self.assertFalse(_det_chunk(0, 0, -16.5).speech_active)   # below the -12.0 speech gate
        self.assertTrue(_det_chunk(0, 0, -11.5).speech_active)    # strictly above -12.0

    def test_good_final_zero_chunk_not_flagged(self):
        # typical good clip: normal chunks then one speech-active zero-token tail chunk
        chunks = [_det_chunk(0, 8, -0.5), _det_chunk(1, 6, -0.6), _det_chunk(2, 0, -0.7)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        # an isolated speech-active zero chunk followed by tokens and another isolated zero
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 5, -0.5), _det_chunk(3, 0, -0.8)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        # long good clip with a final zero tail chunk
        chunks = [_det_chunk(i, 8, -0.6) for i in range(12)] + [_det_chunk(12, 0, -0.7)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)

    def test_speech_initial_zeros_and_noise_not_flagged(self):
        # leading silence (speech-inactive zeros) and speech-initial speech-active zeros before any tokens
        chunks = [_det_chunk(0, 0, -16.6), _det_chunk(1, 0, -16.6), _det_chunk(2, 0, -0.5),
                  _det_chunk(3, 0, -0.6), _det_chunk(4, 5, -0.5), _det_chunk(5, 6, -0.5)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        # loud noise: speech-active zero-token chunks from the start, but never >= 3 tokens
        chunks = [_det_chunk(i, 0, -5.0) for i in range(12)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        # zero-token speech-active run when fewer than MIN_PRIOR_TOKENS (3) tokens exist is ignored
        chunks = [_det_chunk(0, 2, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -0.5)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        # a non-speech zero chunk resets the consecutive speech-active zero run
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5), _det_chunk(3, 0, -0.5)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)

    def test_two_consecutive_speech_active_zero_chunks_flagged_online(self):
        chunks = [_det_chunk(0, 2, -0.5), _det_chunk(1, 2, -0.5), _det_chunk(2, 0, -0.5),
                  _det_chunk(3, 0, -0.6), _det_chunk(4, 0, -0.5), _det_chunk(5, 1, -0.5)]
        det = se.CollapseDetector()
        alerts = [det.update(ch) for ch in chunks]
        self.assertEqual([i for i, a in enumerate(alerts) if a is not None], [3])   # fires on 2nd zero chunk
        alert = alerts[3]
        self.assertEqual(set(alert), {"chunk", "audio_end_s", "reason", "tokens_cumulative", "speech_sec"})
        self.assertEqual(alert["chunk"], 3)
        self.assertEqual(alert["reason"], "zero_run_2")
        self.assertEqual(alert["tokens_cumulative"], 4)
        self.assertAlmostEqual(alert["audio_end_s"], (3 + 1) * 1.28, places=6)
        self.assertAlmostEqual(alert["speech_sec"], 4 * 1.28, places=3)
        self.assertTrue(det.flagged)
        self.assertEqual(det.alert, alert)
        self.assertIsNone(det.finish(chunks))   # belt does not overwrite an online alert
        # alert fires as soon as the second consecutive speech-active zero chunk completes
        chunks2 = [_det_chunk(0, 1, -0.5), _det_chunk(1, 2, -0.5), _det_chunk(2, 1, -0.5),
                   _det_chunk(3, 0, -16.5), _det_chunk(4, 0, -0.5), _det_chunk(5, 0, -0.5)]
        alert2, det2 = _simulate_detector(chunks2)
        self.assertEqual((alert2["chunk"], alert2["reason"], alert2["tokens_cumulative"]), (5, "zero_run_2", 4))
        self.assertTrue(det2.flagged)

    def test_finish_belt_flags_low_trailing_speech_rate(self):
        # alternating speech-active zero chunks and speech-inactive zero chunks never reach a 2-run online,
        # but the trailing 4-chunk tokens/speech-second rate is 0 -> finish belt fires
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5),
                  _det_chunk(3, 0, -0.5), _det_chunk(4, 0, -16.5)]
        det = se.CollapseDetector()
        online = [det.update(ch) for ch in chunks]
        self.assertTrue(all(a is None for a in online))
        self.assertFalse(det.flagged)
        alert = det.finish(chunks)
        self.assertIsNotNone(alert)
        self.assertTrue(det.flagged)
        self.assertEqual(alert["chunk"], 4)
        self.assertEqual(alert["reason"], "finish_rate_W4<0.3")
        self.assertEqual(alert["tokens_cumulative"], 4)
        self.assertAlmostEqual(alert["audio_end_s"], 5 * 1.28, places=6)
        self.assertAlmostEqual(alert["speech_sec"], 3 * 1.28, places=3)   # chunks 0, 1, 3 are speech-active
        self.assertIsNone(det.finish(chunks))   # belt fires once
        # below MIN_SPEECH_SEC (2.0 s) in the trailing window -> no belt flag
        chunks = [_det_chunk(0, 4, -0.5)] + [_det_chunk(i, 0, -16.5) for i in range(1, 6)]
        alert, _ = _simulate_detector(chunks)
        self.assertIsNone(alert)
        # rate >= 0.3 tokens/speech-second -> no belt flag
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 2, -0.5), _det_chunk(2, 2, -0.5),
                  _det_chunk(3, 0, -0.5), _det_chunk(4, 0, -16.5)]
        alert, _ = _simulate_detector(chunks)
        self.assertIsNone(alert)
        # fewer than MIN_PRIOR_TOKENS total -> belt silent
        chunks = [_det_chunk(0, 2, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5),
                  _det_chunk(3, 0, -16.5), _det_chunk(4, 0, -16.5)]
        alert, _ = _simulate_detector(chunks)
        self.assertIsNone(alert)


# ===========================================================================
# Model tests (heavy: patched encoder built once in memory)
# ===========================================================================
class _SpySession:
    """Delegating ORT-session proxy recording what the encoder feeds/gets per graph call."""

    def __init__(self, sess):
        self._sess = sess
        self.out_names = [o.name for o in sess.get_outputs()]
        self.calls = []

    def get_inputs(self):
        return self._sess.get_inputs()

    def get_outputs(self):
        return self._sess.get_outputs()

    def __getattr__(self, name):
        return getattr(self._sess, name)

    def run(self, out_names, feeds):
        rec = {
            "cache_len": int(np.asarray(feeds["cache_len"]).reshape(())),
            "sub_start": int(feeds["sub_start"][0]),
            "length": int(feeds["length"][0]),
            "past_key_shape": tuple(feeds["past_key_0"].shape),
            "past_value_shape": tuple(feeds["past_value_0"].shape),
            "attn_mask_shape": tuple(feeds["attn_mask"].shape),
            "past_key_in": feeds["past_key_0"],
            "past_value_in": feeds["past_value_0"],
        }
        outs = self._sess.run(out_names, feeds)
        d = dict(zip(self.out_names, outs))
        rec["present_key_0"] = d["present_key_0"]
        rec["present_value_0"] = d["present_value_0"]
        self.calls.append(rec)
        return outs


class _FakeBaselineSession:
    """Minimal stand-in for an ORT session built with linpos_cache bytes but with no LinPosCache attached."""

    class _Info:
        def __init__(self, name):
            self.name = name

    def get_inputs(self):
        names = ["audio_signal", "length", "sub_start", "attn_mask", "cache_len"]
        names += [f"conv_state_{k}" for k in range(se.NL)]
        names += [f"past_key_{k}" for k in range(se.NL)]
        names += [f"past_value_{k}" for k in range(se.NL)]
        names += [f"linear_pos_{k}" for k in range(se.NL)]
        return [self._Info(n) for n in names]

    def get_outputs(self):
        names = ["outputs", "encoded_lengths"]
        names += [f"conv_state_next_{k}" for k in range(se.NL)]
        names += [f"present_key_{k}" for k in range(se.NL)]
        names += [f"present_value_{k}" for k in range(se.NL)]
        return [self._Info(n) for n in names]


class _ModelTestBase(unittest.TestCase):
    """Shared fixture for heavy model tests: one patched encoder session with ``GRAPH_OPTS`` + TDT decoder."""

    GRAPH_OPTS = se.DEFAULT_GRAPH_OPTS

    @classmethod
    def setUpClass(cls):
        cls.enc_sess = se.build_encoder_session(lookahead_q=16, threads=2, graph_opts=cls.GRAPH_OPTS)
        cls.tdt = se.TDTDecoder(threads=2)
        with np.load(DATA, allow_pickle=False) as z:
            cls.golden = {k: z[k] for k in z.files}
        cls.audio5 = _read_wav(WAV, 5 * 16000)

    @classmethod
    def tearDownClass(cls):
        del cls.enc_sess, cls.tdt
        gc.collect()

    def _session(self, config="U24", normalizer="running", on_chunk=None) -> se.StatefulParakeetSession:
        cfg = se.get_stream_config(config)
        enc = se.StatefulParakeetEncoder(
            self.enc_sess, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
            cache_window=cfg.cache_window, mask_mode=cfg.mask_mode, hide_lookahead_keys=cfg.hide_lookahead_keys)
        return se.StatefulParakeetSession(enc, self.tdt, normalizer=normalizer, on_chunk=on_chunk)

    @staticmethod
    def _kv_window(cfg):
        """Effective KV past bound W used by the encoder (None = unbounded)."""
        if cfg.cache_window is None:
            return None
        if cfg.left_cache is not None and cfg.left_cache >= 0:
            return max(int(cfg.cache_window), int(cfg.left_cache))
        return int(cfg.cache_window)

    def _check_chunk_geometry(self, chunks, cfg, n_samples, audio_s_fed):
        T_mel = n_samples // 160 + 1
        T_expected = (T_mel + 7) // 8
        W = self._kv_window(cfg)
        frames = _concat_frames(chunks)
        self.assertEqual(frames.shape, (T_expected, 1024))
        self.assertEqual(sum(c.core for c in chunks), T_expected)
        emitted, past = 0, 0
        for i, ch in enumerate(chunks):
            self.assertEqual(ch.chunk, i)
            self.assertEqual(ch.emitted_before, emitted)
            self.assertEqual(ch.emitted_after, emitted + ch.core)
            self.assertEqual(ch.cache_len_before, past)            # KV frames fed as past this call
            exp_past = past + ch.core
            if W is not None:
                exp_past = min(exp_past, W)
            self.assertEqual(ch.cache_len_after, exp_past)         # KV frames kept for next call
            self.assertEqual(ch.pos_core, 8 * emitted)
            self.assertEqual(ch.sub_start, 0 if emitted == 0 else 1)
            self.assertEqual(ch.window_start_mel, 0 if emitted == 0 else 8 * emitted - 8)
            self.assertEqual(ch.T_total, ch.cache_len_before + ch.T_new)
            self.assertEqual(ch.window_mel, ch.window_end_mel - ch.window_start_mel)
            self.assertEqual(ch.T_new, -(-ch.window_mel // 8) - ch.sub_start)
            self.assertLessEqual(ch.core, cfg.core_q)
            self.assertGreater(ch.core, 0)
            self.assertEqual(ch.frames.shape, (ch.core, 1024))
            exp_ready = ((ch.window_end_mel - 1) * 160 + 512 // 2) / 16000.0
            self.assertAlmostEqual(ch.audio_ready_s, exp_ready, places=9)
            self.assertLessEqual(ch.audio_ready_s, audio_s_fed + 0.02)
            self.assertAlmostEqual(ch.core_start_s, (ch.pos_core / 8.0) * 0.08, places=12)
            self.assertAlmostEqual(ch.core_end_s, ((ch.pos_core / 8.0) + ch.core) * 0.08, places=12)
            self.assertAlmostEqual(ch.core_end_s, ch.emitted_after * 0.08, places=12)
            self.assertEqual(ch.n_tokens, len(ch.tokens))
            self.assertEqual(ch.zero_token, len(ch.tokens) == 0)
            self.assertEqual(ch.token_pieces, [t.piece for t in ch.tokens])
            full = ch.window_end_mel == ch.pos_core + 8 * (cfg.core_q + cfg.lookahead)
            if full:  # full lookahead window: core == Q, T_new == Q + A
                self.assertEqual(ch.core, cfg.core_q)
                self.assertEqual(ch.T_new, cfg.core_q + cfg.lookahead)
            else:     # tail chunk: fewer remaining frames than a full window
                self.assertEqual(ch.window_end_mel, T_mel)
            emitted += ch.core
            past = exp_past
        self.assertEqual(emitted, T_expected)
        self.assertTrue(chunks[0].window_end_mel == 8 * (cfg.core_q + cfg.lookahead))
        return frames, T_mel, T_expected


@unittest.skipUnless(MODEL_OK and DATA.exists() and WAV.exists(),
                     "parakeet06b-v2 model / golden reference / wav not available")
class TestStatefulEncoderModel(_ModelTestBase):
    """Default session: bit-exact optimized graph (``linpos_cache`` + ``dw_exact`` + ``nomask``)."""

    def test_default_graph_opts_session_and_linpos_cache(self):
        self.assertEqual(se.DEFAULT_GRAPH_OPTS, ("linpos_cache", "dw_exact", "nomask"))
        self.assertEqual(se._normalize_graph_opts(None), ())
        self.assertEqual(se._normalize_graph_opts(False), ())
        self.assertEqual(se._normalize_graph_opts("none"), ())
        self.assertEqual(se._normalize_graph_opts(True), se.DEFAULT_GRAPH_OPTS)
        self.assertEqual(se._normalize_graph_opts("linpos_cache+dw_exact+nomask"), se.DEFAULT_GRAPH_OPTS)
        self.assertEqual(se._normalize_graph_opts(["linpos", "dw"]), ("linpos_cache", "dw_exact"))
        with self.assertRaises(ValueError):
            se._normalize_graph_opts(["nope"])
        in_names = [i.name for i in self.enc_sess.get_inputs()]
        out_names = [o.name for o in self.enc_sess.get_outputs()]
        self.assertEqual((len(in_names), len(out_names)), (101, 74))
        for k in range(se.NL):
            self.assertIn(f"linear_pos_{k}", in_names)
        self.assertEqual(self.enc_sess._frost_core_q, 16)
        self.assertEqual(self.enc_sess._frost_graph_opts, se.DEFAULT_GRAPH_OPTS)
        cache = self.enc_sess._frost_linpos_cache
        self.assertIsInstance(cache, se.LinPosCache)
        # default U24 pin policy = ramp/steady {40, 56, ..., 168} + tail LRU(2)
        self.assertEqual((cache.pin_base, cache.pin_mod, cache.max_tail_entries), (40, 16, 2))

    def test_linpos_cache_t_total_coverage_shapes_and_policy(self):
        cache = self.enc_sess._frost_linpos_cache
        cache.set_pin_policy(40, 16)
        pinned = {40, 56, 72, 88, 104, 120, 136, 152, 168}
        for T in sorted(pinned):
            o = cache.get(T)
            self.assertEqual(len(o), se.NL)
            self.assertEqual(o[0].shape, (1, 2 * T - 1, 1024))
            self.assertEqual(o[0].dtype, np.float32)
            self.assertTrue(all(a.dtype == np.float32 and a.flags["C_CONTIGUOUS"] for a in o))
            o2 = cache.get(T)
            self.assertIs(o2, o)                     # cache hit returns the same arrays (no recompute)
            self.assertIn(T, cache.pinned)
        # fresh tail T_total: computed once, then served from the LRU
        t_tail = 149
        before = cache.compute_count.get(t_tail, 0)
        o1 = cache.get(t_tail)
        self.assertEqual(o1[0].shape, (1, 2 * t_tail - 1, 1024))
        self.assertEqual(cache.compute_count.get(t_tail), before + 1)
        o2 = cache.get(t_tail)
        self.assertIs(o2, o1)
        self.assertEqual(cache.compute_count.get(t_tail), before + 1)
        # LRU bound: more tail values evict old tail entries, pinned entries stay untouched
        for T in (151, 153, 155, 157):
            cache.get(T)
        self.assertLessEqual(len(cache.tail), cache.max_tail_entries)
        self.assertTrue(pinned.issubset(set(cache.pinned.keys())))
        self.assertIs(cache.get(168), cache.pinned[168])
        self.assertLessEqual(cache.cache_bytes(), 270_000_000)   # 183 MB pinned + <= 66 MB tail
        self.assertEqual(cache.entries(), len(cache.pinned) + len(cache.tail))
        self.assertEqual(set(cache.stats()), {"hits", "misses", "evictions", "pinned", "tail", "entries",
                                              "cache_mb", "pin_base", "pin_mod", "max_tail_entries"})
        with self.assertRaises(ValueError):
            cache.get(se.LINPOS_MAX_T_TOTAL + 1)
        with self.assertRaises(ValueError):
            cache.get(0)

    def test_nomask_guard_and_compatible_configs(self):
        # default U24 (L=W=128, chunk_full, no hidden lookahead keys) is accepted
        enc = self._session("U24").encoder
        self.assertEqual(enc.graph_opts, se.DEFAULT_GRAPH_OPTS)
        self.assertTrue(enc.use_linpos)
        self.assertIs(enc.linpos_cache, self.enc_sess._frost_linpos_cache)
        # unbounded KV cache with finite L -> the attention mask can become non-trivial -> rejected on nomask graph
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128, cache_window=None)
        # hidden lookahead keys (masked) -> rejected
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128, cache_window=128,
                                       hide_lookahead_keys=True)
        # sliding mask -> rejected
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128, cache_window=128,
                                       mask_mode="sliding")
        try:
            se.StatefulParakeetEncoder(self.enc_sess, left_cache=128, cache_window=None)
            self.fail("expected ValueError for nomask + unbounded cache")
        except ValueError as e:
            self.assertIn("graph_opts", str(e))
        # unlimited left window (chunk_full) -> mask always all-False -> accepted
        enc_ok = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=None, cache_window=128)
        self.assertIsNone(enc_ok.left_cache)
        # a session built without the linear_pos cache graph option gets the 77-input reference contract
        fake = _FakeBaselineSession()
        with self.assertRaises(RuntimeError):
            se.StatefulParakeetEncoder(fake, left_cache=128, cache_window=128)

    def test_single_shot_patched_bit_exact_golden(self):
        g = self.golden
        audio, mel, ref = g["audio"], g["mel_norm"], g["enc_frames"]
        self.assertTrue(np.array_equal(audio, _read_wav(WAV, len(audio))))
        np.testing.assert_array_equal(se.mel_frontend(audio), mel)
        frames = se.single_shot_encode(self.enc_sess, mel)
        self.assertEqual(frames.shape, ref.shape)
        self.assertEqual(frames.shape, (int(g["n_frames"]), 1024))
        self.assertEqual(int(g["n_frames"]), (mel.shape[1] + 7) // 8)
        self.assertTrue(np.array_equal(frames, ref), "patched single-shot must be bit-exact with the original encoder")
        self.assertEqual(float(np.abs(frames - ref).max()), 0.0)
        text, _joins, trace = se.batch_tdt(self.tdt, ref, return_trace=True)
        self.assertEqual(text, str(g["text"]))
        self.assertEqual("".join(t["piece"] for t in trace).replace("\u2581", " ").strip(), text)

    def test_streaming_u24_matches_batch_tdt_and_resets(self):
        cfg = se.get_stream_config("U24")
        audio = self.audio5
        hook: list = []
        sess = self._session("U24", "running", on_chunk=hook.append)
        chunks, tokens = _run_chunks(sess, audio, [1600, 800, 3200, 400, 1600])
        self.assertGreaterEqual(len(chunks), 4)  # full chunks mid-stream + tail chunks
        frames, T_mel, T_expected = self._check_chunk_geometry(chunks, cfg, len(audio), len(audio) / 16000.0)
        # per-chunk hook + session.chunks exposure (collapse-detector hooks)
        self.assertEqual(len(hook), len(chunks))
        self.assertEqual([c.chunk for c in hook], [c.chunk for c in chunks])
        self.assertIs(hook[0], chunks[0])
        self.assertEqual([c.n_tokens for c in hook], [len(c.tokens) for c in chunks])
        self.assertEqual([(e.frame, e.piece) for c in hook for e in c.tokens],
                         [(e.frame, e.piece) for e in tokens])
        self.assertEqual([c.emitted_after for c in sess.chunks], [c.emitted_after for c in chunks])
        self.assertEqual(sess.chunk_token_counts, [len(c.tokens) for c in chunks])
        self.assertEqual(sess.encoder.past_len, chunks[-1].cache_len_after)
        # detector signals on every chunk; normal 5 s clip is not flagged
        self.assertFalse(sess.collapse_flagged)
        self.assertIsNone(sess.collapse_alert)
        self.assertEqual(sess.text_source, "streaming")
        self.assertFalse(sess.replaced_provisional)
        cumulative = 0
        for ch in chunks:
            cumulative += ch.tokens_emitted
            self.assertEqual(ch.tokens_emitted, len(ch.tokens))
            self.assertEqual(ch.tokens_cumulative, cumulative)
            self.assertIsNotNone(ch.raw_mel_max)
            self.assertEqual(ch.speech_active, ch.raw_mel_max > se.GATE_RAW_MEL_MAX)
            self.assertTrue(ch.speech_active)   # 5 s of real speech
            self.assertIsInstance(ch.joiner, dict)
            self.assertEqual(set(ch.joiner), {"n_joins", "n_blank_joins", "frames_advanced"})
            self.assertLess(ch.raw_mel_max, 10.0)
        self.assertEqual(cumulative, len(tokens))
        self.assertEqual(sess.encoder.n_mel, T_mel)
        self.assertEqual(T_expected, -(-T_mel // 8))
        # incremental TDT == batch TDT on the exact encoder frames
        btext, bjoins, btrace = se.batch_tdt(self.tdt, frames, return_trace=True)
        self.assertEqual(sess.text, btext)
        self.assertTrue(sess.text)
        self.assertEqual(sess.tdt.joins, bjoins)
        self.assertEqual(sess.tdt.n_frames, len(frames))
        self.assertEqual([(t["frame"], t["token"], t["piece"]) for t in sess.trace],
                         [(t["frame"], t["token"], t["piece"]) for t in btrace])
        # token timestamps / frames / lags
        self.assertEqual([e.index for e in tokens], list(range(len(tokens))))
        self.assertEqual([(e.frame, e.token, e.piece) for e in tokens],
                         [(t["frame"], t["token"], t["piece"]) for t in sess.trace])
        self.assertEqual([e.frame for e in tokens], sorted(e.frame for e in tokens))
        token_chunks = {ch.chunk: ch for ch in chunks}
        for e in tokens:
            self.assertAlmostEqual(e.t_s, (e.frame + 1) * 0.08, places=12)
            self.assertEqual(e.chunk_audio_ready_s, token_chunks[e.chunk].audio_ready_s)
            self.assertAlmostEqual(e.lag_s, e.chunk_audio_ready_s - e.t_s, places=12)
            ch = token_chunks[e.chunk]
            if ch.T_new == cfg.core_q + cfg.lookahead:
                self.assertGreaterEqual(e.lag_s, 1.9)   # U24: ~1.93 - 3.13 s behind the audio clock
                self.assertLessEqual(e.lag_s, 3.13)
        self.assertTrue(all(0 <= e.frame < T_expected for e in tokens))
        # finish is idempotent
        self.assertEqual(sess.finish().chunks, [])
        self.assertTrue(sess.finished)
        with self.assertRaises(RuntimeError):
            sess.feed_audio(audio[:160])
        # linear_pos cache: miss compute attributed to enc_s (linpos_prefix_s), later T_total hits cached
        self.assertGreaterEqual(sess.encoder.linpos_prefix_s, 0.0)
        self.assertGreaterEqual(self.enc_sess._frost_linpos_cache.hits, 1)
        # ---- reset: state cleared, second run identical, single-shot still bit-exact ----
        sess.reset()
        self.assertEqual(sess.encoder.cache_len, 0)
        self.assertEqual(sess.encoder.past_len, 0)
        self.assertEqual(sess.encoder.n_mel, 0)
        self.assertEqual(len(sess.tokens), 0)
        self.assertEqual(sess.chunks, [])
        self.assertEqual(sess.chunk_token_counts, [])
        self.assertEqual(sess.text, "")
        self.assertFalse(sess.finished)
        for st in sess.encoder._conv_state.values():
            self.assertFalse(st.any())
        for k in range(se.NL):
            self.assertEqual(sess.encoder._past_key[f"past_key_{k}"].shape, (1, 8, 128, 0))
            self.assertEqual(sess.encoder._past_value[f"past_value_{k}"].shape, (1, 8, 0, 128))
        hook.clear()
        chunks2, tokens2 = _run_chunks(sess, audio, [1600, 800, 3200, 400, 1600])
        self.assertEqual(len(hook), len(chunks))
        self.assertEqual(len(chunks2), len(chunks))
        self.assertTrue(np.array_equal(_concat_frames(chunks2), frames))
        self.assertEqual(sess.text, btext)
        self.assertEqual([(e.frame, e.piece) for e in tokens2], [(e.frame, e.piece) for e in tokens])
        # single-shot on the patched session is still bit-exact with the original encoder
        g = self.golden
        self.assertTrue(np.array_equal(se.single_shot_encode(self.enc_sess, g["mel_norm"]), g["enc_frames"]))

    def test_utterance_norm_matches_feed_mel_and_running_is_chunk_invariant(self):
        cfg = se.get_stream_config("U24")
        audio = self.audio5
        # (a) utterance normalizer over raw audio == pre-normalized mel_frontend via feed_mel
        s_utt = self._session("U24", "utterance")
        chunks_u, tokens_u = _run_chunks(s_utt, audio, [1600, 320, 4000])
        frames_u = _concat_frames(chunks_u)
        text_u = s_utt.text
        self.assertTrue(text_u)
        self._check_chunk_geometry(chunks_u, cfg, len(audio), len(audio) / 16000.0)
        s_mel = self._session("U24", "running")
        res = s_mel.feed_mel(se.mel_frontend(audio))
        chunks_m, tokens_m = list(res.chunks), list(res.tokens)
        res = s_mel.finish()
        chunks_m += res.chunks
        tokens_m += res.tokens
        self.assertTrue(np.array_equal(_concat_frames(chunks_m), frames_u))
        self.assertEqual(s_mel.text, text_u)
        self.assertEqual([(e.frame, e.piece) for e in tokens_m], [(e.frame, e.piece) for e in tokens_u])
        btext, _ = se.batch_tdt(self.tdt, frames_u)
        self.assertEqual(text_u, btext)
        # (b) feed_audio in tiny 20 ms chunks == bulk feed under causal running normalization
        s_small = self._session("U24", "running")
        chunks_s, tokens_s = _run_chunks(s_small, audio, [320])
        s_bulk = self._session("U24", "running")
        r = s_bulk.feed_audio(audio)
        chunks_b, tokens_b = list(r.chunks), list(r.tokens)
        r = s_bulk.finish()
        chunks_b += r.chunks
        tokens_b += r.tokens
        self.assertGreater(len(chunks_s), 0)
        self.assertTrue(np.array_equal(_concat_frames(chunks_s), _concat_frames(chunks_b)))
        self.assertEqual([(c.T_new, c.core, c.window_end_mel) for c in chunks_s],
                         [(c.T_new, c.core, c.window_end_mel) for c in chunks_b])
        self.assertEqual(s_small.text, s_bulk.text)
        self.assertEqual([(e.frame, e.piece, e.t_s) for e in tokens_s], [(e.frame, e.piece, e.t_s) for e in tokens_b])
        # running vs utterance normalization differ (sanity: causal stats are actually used)
        self.assertFalse(np.array_equal(_concat_frames(chunks_s), frames_u))

    def test_u16_experimental_warning_and_encoder_api(self):
        cfg = se.get_stream_config("U16")
        self.assertTrue(cfg.experimental)
        audio = self.audio5
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sess = self._session("U16", "utterance")
        self.assertTrue(any(issubclass(w.category, UserWarning) and "unreliable" in str(w.message) for w in caught),
                        [str(w.message) for w in caught])
        chunks, tokens = _run_chunks(sess, audio, [1600, 800, 3200])
        frames, T_mel, T_expected = self._check_chunk_geometry(chunks, cfg, len(audio), len(audio) / 16000.0)
        self.assertEqual(chunks[0].T_new, 32)   # Q16 + A16
        self.assertEqual(chunks[0].core, 16)
        btext, bjoins = se.batch_tdt(self.tdt, frames)
        self.assertEqual(sess.text, btext)
        self.assertTrue(sess.text)
        self.assertEqual(sess.tdt.joins, bjoins)
        # encoder-level API: defaults are the fixed U24 (L=128, W=128)
        enc = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24)
        self.assertEqual((enc.left_cache, enc.cache_window, enc.kv_window), (128, 128, 128))
        mel = se.mel_frontend(audio)
        f1 = enc.process_mel_window(mel[:, :8 * 40])       # exactly one full window (Q+A)
        self.assertEqual(f1.shape, (16, 1024))
        self.assertEqual((enc.cache_len, enc.past_len), (16, 16))
        self.assertEqual(enc.cache8.shape, (128, 8))
        self.assertTrue(np.array_equal(enc.cache8, mel[:, 8 * 16 - 8:8 * 16]))
        f2 = enc.process_mel_window(mel[:, 8 * 40:], final=True)
        all_f = np.concatenate([f1, f2], axis=0)
        self.assertEqual(all_f.shape, (T_expected, 1024))
        self.assertEqual(enc.cache_len, T_expected)
        self.assertEqual(enc.past_len, min(T_expected, 128))
        # fresh U24 session fed via feed_mel must produce the same first chunk
        sess2 = self._session("U24", "running")
        s2 = sess2.feed_mel(mel[:, :8 * 40])
        self.assertEqual(len(s2.chunks), 1)
        self.assertTrue(np.array_equal(s2.chunks[0].frames, f1))
        self.assertEqual(sess2.encoder.cache_len, 16)
        # effective KV window is never allowed below L (slicing must not drop keys the mask attends to)
        enc_w = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=96, cache_window=32)
        self.assertEqual(enc_w.cache_window, 96)
        # mismatched core_q against session built for 16 is rejected
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(self.enc_sess, core_q=8, lookahead=8)

    def test_collapse_detector_and_whole_file_fallback_replacement(self):
        audio = self.audio5
        # (a) normal audio: detector signals populated, not flagged, no fallback
        sess = self._session("U24", "running")
        res = sess.feed_audio(audio)
        chunks, tokens = list(res.chunks), list(res.tokens)
        fin = sess.finish()
        chunks += fin.chunks
        tokens += fin.tokens
        self.assertFalse(sess.collapse_flagged)
        self.assertIsNone(sess.collapse_alert)
        self.assertFalse(fin.replaced_provisional)
        self.assertFalse(sess.replaced_provisional)
        self.assertEqual(fin.text_source, "streaming")
        self.assertEqual(sess.text_source, "streaming")
        self.assertIsNone(fin.provisional_text)
        self.assertIsNone(fin.fallback_elapsed_s)
        self.assertEqual(fin.text, sess.text)
        self.assertEqual(fin.text, se.batch_tdt(self.tdt, _concat_frames(chunks))[0])
        self.assertIsNone(res.collapse_alert)
        # (b) forced flag: finish() runs the whole-file fallback once and replaces the provisional text
        class _ForceFlag(se.CollapseDetector):
            def update(self, chunk):
                if self.alert is None:
                    self.alert = {"chunk": 0, "audio_end_s": round(chunk.core_end_s, 4), "reason": "forced_test",
                                  "tokens_cumulative": 0, "speech_sec": 0.0}
                    return self.alert
                return None

        # streaming reference on the same audio (no detector) for the provisional text
        sess_ref = self._session("U24", "running")
        r_ref = sess_ref.feed_audio(audio)
        f_ref = sess_ref.finish()
        stream_ref_text = sess_ref.text
        self.assertTrue(stream_ref_text)

        sess2 = self._session("U24", "running")
        sess2.detector = _ForceFlag()
        res = sess2.feed_audio(audio)
        live_tokens = list(res.tokens)
        self.assertIsNotNone(res.collapse_alert)
        self.assertEqual(res.collapse_alert["reason"], "forced_test")
        self.assertTrue(sess2.collapse_flagged)
        self.assertEqual(sess2.text_source, "streaming")   # fallback only runs in finish()
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_single, \
                mock.patch.object(se, "batch_tdt", wraps=se.batch_tdt) as spy_batch:
            fin = sess2.finish()
        self.assertEqual((spy_single.call_count, spy_batch.call_count), (1, 1))
        self.assertTrue(fin.replaced_provisional)
        self.assertTrue(sess2.replaced_provisional)
        self.assertEqual(fin.text_source, "fallback_whole")
        self.assertEqual(sess2.text_source, "fallback_whole")
        self.assertEqual(fin.collapse_alert["reason"], "forced_test")
        self.assertEqual(sess2.collapse_alert, fin.collapse_alert)
        self.assertIsNotNone(fin.fallback_elapsed_s)
        self.assertGreater(fin.fallback_elapsed_s, 0.0)
        self.assertEqual(fin.fallback_elapsed_s, sess2.fallback_elapsed_s)
        # fallback text == independent whole-file single-shot encode + batch TDT on utterance-normalized mel
        ref_mel = se.mel_frontend(audio)
        ref_frames = se.single_shot_encode(self.enc_sess, ref_mel)
        ref_text, ref_joins, ref_trace = se.batch_tdt(self.tdt, ref_frames, return_trace=True)
        self.assertEqual(fin.text, ref_text)
        self.assertEqual(sess2.text, ref_text)
        self.assertEqual(sess2.raw, "".join(t["piece"] for t in ref_trace))
        self.assertEqual(fin.provisional_text, stream_ref_text)
        self.assertEqual(sess2.provisional_text, stream_ref_text)
        self.assertEqual(fin.text, sess2.text)
        self.assertEqual(sess2.fallback_stats["n_tokens"], len(ref_trace))
        self.assertEqual(sess2.fallback_stats["frames"], ref_frames.shape[0])
        # finish is idempotent: fallback not re-run, same replacement result
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_single2:
            fin2 = sess2.finish()
        self.assertEqual(spy_single2.call_count, 0)
        self.assertTrue(fin2.replaced_provisional)
        self.assertEqual(fin2.text, ref_text)
        self.assertEqual(fin2.provisional_text, stream_ref_text)
        self.assertEqual(fin2.fallback_elapsed_s, fin.fallback_elapsed_s)
        self.assertEqual(fin2.chunks, [])
        # reset clears detector + fallback state
        sess2.reset()
        self.assertFalse(sess2.collapse_flagged)
        self.assertIsNone(sess2.collapse_alert)
        self.assertFalse(sess2.replaced_provisional)
        self.assertEqual(sess2.text_source, "streaming")
        self.assertEqual(sess2.text, "")
        self.assertIsNone(sess2.fallback_elapsed_s)
        self.assertEqual(sess2.chunks, [])
        self.assertEqual(sess2.tokens, [])
        # after reset, swap the synthetic detector back to the default one: same session streams normally again
        sess2.detector = se.CollapseDetector()
        res3 = sess2.feed_audio(audio)
        fin3 = sess2.finish()
        self.assertFalse(sess2.collapse_flagged)
        self.assertFalse(fin3.replaced_provisional)
        self.assertEqual(fin3.text, stream_ref_text)
        self.assertEqual(fin3.text_source, "streaming")
        self.assertEqual(len(fin3.chunks) + len(res3.chunks), len(sess_ref.chunks))



@unittest.skipUnless(MODEL_OK and DATA.exists() and WAV.exists(),
                     "parakeet06b-v2 model / golden reference / wav not available")
class TestStatefulEncoderMaskedGraph(_ModelTestBase):
    """Session with linpos_cache + dw_exact but WITHOUT ``nomask`` (mask Where/Cast kept).

    Required for configurations whose attention mask can be non-trivial: the unbounded-KV-cache
    reference (past_len > L -> oldest keys masked), sliding masks, hide_lookahead_keys=True.
    """

    GRAPH_OPTS = ("linpos_cache", "dw_exact")

    def test_session_graph_opts_tags_and_masked_configs(self):
        in_names = [i.name for i in self.enc_sess.get_inputs()]
        self.assertEqual((len(in_names), len(self.enc_sess.get_outputs())), (101, 74))
        self.assertEqual(in_names.count("linear_pos_0"), 1)
        self.assertEqual(self.enc_sess._frost_graph_opts, ("linpos_cache", "dw_exact"))
        self.assertNotIn("nomask", self.enc_sess._frost_graph_opts)
        cfg = se.get_stream_config("U24")
        enc_hidden = se.StatefulParakeetEncoder(
            self.enc_sess, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
            cache_window=cfg.cache_window, mask_mode=cfg.mask_mode, hide_lookahead_keys=True)
        self.assertTrue(enc_hidden.hide_lookahead_keys)
        self.assertEqual(enc_hidden.graph_opts, ("linpos_cache", "dw_exact"))
        enc_slide = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128,
                                               cache_window=128, mask_mode="sliding")
        self.assertEqual(enc_slide.mask_mode, "sliding")
        enc_unb = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128, cache_window=None)
        self.assertIsNone(enc_unb.cache_window)

    def test_bounded_kv_cache_matches_unbounded_and_bounds_t_total(self):
        # 18 s real speech: KV cache exceeds W=128 frames (~10.2 s)
        audio = _read_wav(WAV, 18 * 16000)
        mel = se.mel_frontend(audio)
        cfg_a = se.get_stream_config("U24")
        self.assertEqual((cfg_a.left_cache, cfg_a.cache_window), (128, 128))
        spy_a = _SpySession(self.enc_sess)
        enc_a = se.StatefulParakeetEncoder(spy_a, core_q=16, lookahead=24, left_cache=128, cache_window=128)
        sess_a = se.StatefulParakeetSession(enc_a, self.tdt, normalizer="running")
        ra = sess_a.feed_mel(mel)
        fa = sess_a.finish()
        chunks_a = ra.chunks + fa.chunks
        tokens_a = ra.tokens + fa.tokens
        self.assertGreater(len(chunks_a), 10)
        frames_a, T_mel, T_expected = self._check_chunk_geometry(chunks_a, cfg_a, len(audio), len(audio) / 16000.0)
        # bounded slicing engaged: past_len pinned at W=128, T_total bounded by W + Q + A
        W = 128
        self.assertTrue(any(c.cache_len_before == W and c.cache_len_after == W for c in chunks_a))
        self.assertTrue(all(c.cache_len_before <= W and c.cache_len_after <= W for c in chunks_a))
        self.assertTrue(all(c.T_total <= W + cfg_a.core_q + cfg_a.lookahead for c in chunks_a))
        self.assertEqual(max(c.T_total for c in chunks_a), W + cfg_a.core_q + cfg_a.lookahead)
        self.assertEqual(enc_a.past_len, W)
        self.assertEqual(enc_a.cache_len, T_expected)
        for k in range(se.NL):
            self.assertEqual(enc_a._past_key[f"past_key_{k}"].shape, (1, 8, 128, W))
            self.assertEqual(enc_a._past_value[f"past_value_{k}"].shape, (1, 8, W, 128))
        # what the graph is actually fed each call == slice geometry + exact last-W KV frames
        self.assertEqual(len(spy_a.calls), len(chunks_a))
        for call, ch in zip(spy_a.calls, chunks_a):
            self.assertEqual(call["cache_len"], ch.cache_len_before)
            self.assertEqual(call["sub_start"], ch.sub_start)
            self.assertEqual(call["length"], ch.window_mel)
            self.assertEqual(call["past_key_shape"], (1, 8, 128, ch.cache_len_before))
            self.assertEqual(call["past_value_shape"], (1, 8, ch.cache_len_before, 128))
            self.assertEqual(call["attn_mask_shape"], (1, 1, ch.T_new, ch.T_total))
        self.assertEqual(spy_a.calls[0]["past_key_shape"], (1, 8, 128, 0))
        n_dropped = 0
        for i in range(1, len(spy_a.calls)):
            prev, cur = spy_a.calls[i - 1], spy_a.calls[i]
            prev_ch = chunks_a[i - 1]
            keep = prev_ch.cache_len_after
            lo = prev_ch.cache_len_before + prev_ch.core - keep
            hi = prev_ch.cache_len_before + prev_ch.core
            self.assertTrue(np.array_equal(cur["past_key_in"], prev["present_key_0"][:, :, :, lo:hi]),
                            f"past_key fed at call {i} != present_key[{lo}:{hi}] from call {i - 1}")
            self.assertTrue(np.array_equal(cur["past_value_in"], prev["present_value_0"][:, :, lo:hi, :]),
                            f"past_value fed at call {i} != present_value[{lo}:{hi}] from call {i - 1}")
            if keep == W and prev_ch.cache_len_before + prev_ch.core > W:
                n_dropped += 1
        self.assertGreater(n_dropped, 0)   # at least one call dropped oldest cached frames
        # unbounded reference: same L=128 mask, no KV slicing (cache_window=None)
        cfg_b = se.StreamConfig("U24_unbounded", core_q=16, lookahead=24, left_cache=128, cache_window=None)
        spy_b = _SpySession(self.enc_sess)
        enc_b = se.StatefulParakeetEncoder(spy_b, core_q=16, lookahead=24, left_cache=128, cache_window=None)
        sess_b = se.StatefulParakeetSession(enc_b, self.tdt, normalizer="running")
        rb = sess_b.feed_mel(mel)
        fb = sess_b.finish()
        chunks_b = rb.chunks + fb.chunks
        tokens_b = rb.tokens + fb.tokens
        frames_b, _, _ = self._check_chunk_geometry(chunks_b, cfg_b, len(audio), len(audio) / 16000.0)
        self.assertEqual(enc_b.past_len, T_expected)
        self.assertTrue(all(c.cache_len_after == c.emitted_after for c in chunks_b))
        self.assertGreater(max(c.T_total for c in chunks_b), W + cfg_b.core_q + cfg_b.lookahead)
        self.assertEqual(spy_b.calls[-1]["cache_len"], chunks_b[-1].cache_len_before)
        # sliced vs unbounded: tiny numerical differences from reduction order, identical tokens/transcript
        max_abs = float(np.abs(frames_a - frames_b).max())
        mean_abs = float(np.abs(frames_a - frames_b).mean())
        self.assertLess(max_abs, 0.25, f"slice-vs-unbounded max_abs={max_abs} mean_abs={mean_abs}")
        self.assertEqual(len(tokens_a), len(tokens_b))
        self.assertEqual([(e.frame, e.piece, e.t_s) for e in tokens_a], [(e.frame, e.piece, e.t_s) for e in tokens_b])
        self.assertEqual(sess_a.text, sess_b.text)
        self.assertTrue(sess_a.text)
        # incremental TDT == batch TDT on the sliced frames as well
        btext, bjoins = se.batch_tdt(self.tdt, frames_a)
        self.assertEqual(sess_a.text, btext)
        self.assertEqual(sess_a.tdt.joins, bjoins)
        self.assertEqual(sum(c.n_tokens for c in chunks_a), len(tokens_a))
        # feed_mel mode has no raw mel/audio: detector signals are None/inactive, no flag, no fallback
        self.assertTrue(all(c.raw_mel_max is None and not c.speech_active for c in chunks_a))
        self.assertFalse(sess_a.collapse_flagged)
        self.assertEqual(sess_a.text_source, "streaming")
        self.assertFalse(sess_a.replaced_provisional)
        # texts from feed_mel and feed_audio(utterance) are identical (offline raw log-mel path)
        sess_c = self._session("U24", "utterance")
        rc = sess_c.feed_audio(audio)
        fc2 = sess_c.finish()
        self.assertTrue(np.array_equal(_concat_frames(rc.chunks + fc2.chunks), frames_a))
        self.assertEqual(sess_c.text, sess_a.text)
        self.assertFalse(sess_c.collapse_flagged)   # 18 s good speech clip: no alert, no fallback
        self.assertEqual(fc2.text_source, "streaming")
        self.assertTrue(all(c.speech_active for c in (rc.chunks + fc2.chunks)))

if __name__ == "__main__":
    unittest.main()
