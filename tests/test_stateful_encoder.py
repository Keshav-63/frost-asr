"""Tests for the opt-in state-cached streaming Parakeet encoder module.

Fast tests (frontend / normalizers / mask) need only numpy + sherpa_mel.
Model tests build the patched encoder in memory from
``models-native/parakeet06b-v2`` (skipped when the model files are absent) and
use the golden single-shot reference in ``tests/data/stateful_golden.npz``,
which was generated from the *original* ``encoder.int8.onnx`` on the first
2.0 s of ``testing_video_english_16k.wav`` (audio, mel_norm, encoder frames,
greedy TDT text).
"""
from __future__ import annotations

import gc
import sys
import unittest
import wave
from pathlib import Path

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
        self.assertEqual((u24.core_q, u24.lookahead, u24.left_cache, u24.hide_lookahead_keys), (16, 24, 32, False))
        u16 = se.get_stream_config("U16")
        self.assertEqual((u16.core_q, u16.lookahead), (16, 16))
        self.assertEqual(se.DEFAULT_CONFIG, "U24")
        self.assertEqual(se.DEFAULT_NORMALIZER, "running")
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
        self.assertFalse(se.make_attn_mask(4, 0, 32, "chunk_full").any())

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
# Model tests (heavy: patched encoder built once in memory)
# ===========================================================================
@unittest.skipUnless(MODEL_OK and DATA.exists() and WAV.exists(),
                     "parakeet06b-v2 model / golden reference / wav not available")
class TestStatefulEncoderModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enc_sess = se.build_encoder_session(lookahead_q=16, threads=2)
        cls.tdt = se.TDTDecoder(threads=2)
        with np.load(DATA, allow_pickle=False) as z:
            cls.golden = {k: z[k] for k in z.files}
        cls.audio5 = _read_wav(WAV, 5 * 16000)

    @classmethod
    def tearDownClass(cls):
        del cls.enc_sess, cls.tdt
        gc.collect()

    def _session(self, config="U24", normalizer="running") -> se.StatefulParakeetSession:
        cfg = se.get_stream_config(config)
        enc = se.StatefulParakeetEncoder(
            self.enc_sess, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
            mask_mode=cfg.mask_mode, hide_lookahead_keys=cfg.hide_lookahead_keys)
        return se.StatefulParakeetSession(enc, self.tdt, normalizer=normalizer)

    def _check_chunk_geometry(self, chunks, cfg, n_samples, audio_s_fed):
        T_mel = n_samples // 160 + 1
        T_expected = (T_mel + 7) // 8
        frames = _concat_frames(chunks)
        self.assertEqual(frames.shape, (T_expected, 1024))
        self.assertEqual(sum(c.core for c in chunks), T_expected)
        cache = 0
        for i, ch in enumerate(chunks):
            self.assertEqual(ch.chunk, i)
            self.assertEqual(ch.cache_len_before, cache)
            self.assertEqual(ch.cache_len_after, cache + ch.core)
            self.assertEqual(ch.pos_core, 8 * cache)
            self.assertEqual(ch.sub_start, 0 if cache == 0 else 1)
            self.assertEqual(ch.window_start_mel, 0 if cache == 0 else 8 * cache - 8)
            self.assertEqual(ch.T_total, cache + ch.T_new)
            self.assertEqual(ch.window_mel, ch.window_end_mel - ch.window_start_mel)
            self.assertEqual(ch.T_new, -(-ch.window_mel // 8) - ch.sub_start)
            self.assertLessEqual(ch.core, cfg.core_q)
            self.assertGreater(ch.core, 0)
            self.assertEqual(ch.frames.shape, (ch.core, 1024))
            exp_ready = ((ch.window_end_mel - 1) * 160 + 512 // 2) / 16000.0
            self.assertAlmostEqual(ch.audio_ready_s, exp_ready, places=9)
            self.assertLessEqual(ch.audio_ready_s, audio_s_fed + 0.02)
            full = ch.window_end_mel == ch.pos_core + 8 * (cfg.core_q + cfg.lookahead)
            if full:  # full lookahead window: core == Q, T_new == Q + A
                self.assertEqual(ch.core, cfg.core_q)
                self.assertEqual(ch.T_new, cfg.core_q + cfg.lookahead)
            else:     # tail chunk: fewer remaining frames than a full window
                self.assertEqual(ch.window_end_mel, T_mel)
            cache += ch.core
        self.assertEqual(cache, T_expected)
        self.assertTrue(chunks[0].window_end_mel == 8 * (cfg.core_q + cfg.lookahead))
        return frames, T_mel, T_expected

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
        sess = self._session("U24", "running")
        chunks, tokens = _run_chunks(sess, audio, [1600, 800, 3200, 400, 1600])
        self.assertGreaterEqual(len(chunks), 4)  # full chunks mid-stream + tail chunks
        frames, T_mel, T_expected = self._check_chunk_geometry(chunks, cfg, len(audio), len(audio) / 16000.0)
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
        # ---- reset: state cleared, second run identical, single-shot still bit-exact ----
        sess.reset()
        self.assertEqual(sess.encoder.cache_len, 0)
        self.assertEqual(sess.encoder.n_mel, 0)
        self.assertEqual(len(sess.tokens), 0)
        self.assertEqual(sess.text, "")
        self.assertFalse(sess.finished)
        for st in sess.encoder._conv_state.values():
            self.assertFalse(st.any())
        for k in range(se.NL):
            self.assertEqual(sess.encoder._past_key[f"past_key_{k}"].shape, (1, 8, 128, 0))
            self.assertEqual(sess.encoder._past_value[f"past_value_{k}"].shape, (1, 8, 0, 128))
        chunks2, tokens2 = _run_chunks(sess, audio, [1600, 800, 3200, 400, 1600])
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

    def test_u16_config_and_encoder_api(self):
        cfg = se.get_stream_config("U16")
        audio = self.audio5
        sess = self._session("U16", "utterance")
        chunks, tokens = _run_chunks(sess, audio, [1600, 800, 3200])
        frames, T_mel, T_expected = self._check_chunk_geometry(chunks, cfg, len(audio), len(audio) / 16000.0)
        self.assertEqual(chunks[0].T_new, 32)   # Q16 + A16
        self.assertEqual(chunks[0].core, 16)
        btext, bjoins = se.batch_tdt(self.tdt, frames)
        self.assertEqual(sess.text, btext)
        self.assertTrue(sess.text)
        self.assertEqual(sess.tdt.joins, bjoins)
        # encoder-level API: process_mel_window returns core frames and supports final flush
        enc = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24)
        mel = se.mel_frontend(audio)
        f1 = enc.process_mel_window(mel[:, :8 * 40])       # exactly one full window (Q+A)
        self.assertEqual(f1.shape, (16, 1024))
        self.assertEqual(enc.cache_len, 16)
        self.assertEqual(enc.cache8.shape, (128, 8))
        self.assertTrue(np.array_equal(enc.cache8, mel[:, 8 * 16 - 8:8 * 16]))
        f2 = enc.process_mel_window(mel[:, 8 * 40:], final=True)
        all_f = np.concatenate([f1, f2], axis=0)
        self.assertEqual(all_f.shape, (T_expected, 1024))
        self.assertEqual(enc.cache_len, T_expected)
        # fresh U24 session fed via feed_mel must produce the same first chunk
        sess2 = self._session("U24", "running")
        s2 = sess2.feed_mel(mel[:, :8 * 40])
        self.assertEqual(len(s2.chunks), 1)
        self.assertTrue(np.array_equal(s2.chunks[0].frames, f1))
        self.assertEqual(sess2.encoder.cache_len, 16)
        # mismatched core_q against session built for 16 is rejected
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(self.enc_sess, core_q=8, lookahead=8)


if __name__ == "__main__":
    unittest.main()
