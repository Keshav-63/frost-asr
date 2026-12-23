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


def _run_ticks(session: se.StatefulParakeetSession, audio: np.ndarray, tick: int = 1600):
    """Feed audio in fixed 100 ms quanta (like the live server), then finish.

    Returns ``(feed_results, fin)`` where ``feed_results`` holds one ``StepResult`` per tick.
    """
    out = []
    for pos in range(0, len(audio), tick):
        out.append(session.feed_audio(audio[pos:pos + tick]))
    fin = session.finish()
    return out, fin


def _committed_signature(chunks, tokens, fin, sess):
    """Comparable committed-stream signature (grid, tokens, final text/raw/source)."""
    return {
        "grid": [(c.chunk, c.emitted_before, c.emitted_after, c.core, c.pos_core, c.T_new,
                  round(float(c.audio_ready_s), 9)) for c in chunks],
        "tokens": [(t.index, t.frame, t.token, t.piece, round(float(t.t_s), 9), t.chunk) for t in tokens],
        "text": fin.text, "raw": sess.raw, "text_source": fin.text_source,
        "replaced": bool(fin.replaced_provisional), "collapse_flagged": bool(sess.collapse_flagged),
        "provisional_text": fin.provisional_text,
        "chunk_tokens": [[(t.frame, t.piece) for t in c.tokens] for c in chunks],
    }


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

    def test_running_normalizer_block_causal_and_chunk_invariant(self):
        rng = np.random.default_rng(1)
        raw = rng.normal(size=(128, 500)).astype(np.float32)
        r = se.RunningNormalizer()
        a = np.concatenate([r.update(raw), r.flush()], axis=1)
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a.shape, raw.shape)
        # arbitrary chunk splits (including sub-block calls) produce identical output after flush
        r2 = se.RunningNormalizer()
        outs = []
        pos = 0
        for size in (1, 5, 127, 1, 64, 3, 128, 100, 71):
            if pos >= raw.shape[1]:
                break
            end = min(raw.shape[1], pos + size)
            o = r2.update(raw[:, pos:end])
            if o.shape[1]:
                outs.append(o)
            pos = end
        if pos < raw.shape[1]:
            o = r2.update(raw[:, pos:])
            if o.shape[1]:
                outs.append(o)
        o = r2.flush()
        if o.shape[1]:
            outs.append(o)
        b = np.concatenate(outs, axis=1) if outs else np.zeros((128, 0), np.float32)
        self.assertTrue(np.array_equal(a, b))
        # block schedule aligns first windows: 128, 192, 256, 320, 448, 576, ...
        r3 = se.RunningNormalizer()
        self.assertEqual(r3.update(raw[:, :127]).shape[1], 0)
        self.assertEqual(r3.update(raw[:, 127:128]).shape[1], 128)
        self.assertEqual(r3.update(raw[:, 128:191]).shape[1], 0)
        self.assertEqual(r3.update(raw[:, 191:192]).shape[1], 64)
        self.assertEqual(r3.update(raw[:, 192:255]).shape[1], 0)
        self.assertEqual(r3.update(raw[:, 255:256]).shape[1], 64)
        self.assertEqual(r3.update(raw[:, 256:319]).shape[1], 0)
        self.assertEqual(r3.update(raw[:, 319:320]).shape[1], 64)
        self.assertEqual(r3.update(raw[:, 320:447]).shape[1], 0)
        self.assertEqual(r3.update(raw[:, 447:448]).shape[1], 128)
        # inclusive per-block stats: first block normalized to ~zero mean / unit variance per feature
        first = a[:, :128].astype(np.float64)
        np.testing.assert_allclose(first.mean(axis=1), 0.0, atol=1e-4)
        np.testing.assert_allclose(first.var(axis=1), 1.0, atol=1e-4)
        # block causality: future blocks do not change earlier normalized frames
        raw2 = raw.copy()
        raw2[:, 320:] += 100.0
        r4 = se.RunningNormalizer()
        d = np.concatenate([r4.update(raw2), r4.flush()], axis=1)
        self.assertTrue(np.array_equal(d[:, :320], a[:, :320]))
        # short partial block is buffered until flush
        r5 = se.RunningNormalizer()
        self.assertEqual(r5.update(raw[:, :31]).shape[1], 0)
        fl = r5.flush()
        self.assertEqual(fl.shape, (128, 31))
        self.assertEqual(r5.flush().shape, (128, 0))
        np.testing.assert_allclose(fl.astype(np.float64).mean(axis=1), 0.0, atol=1e-4)
        self.assertEqual(r5.count, 31)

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

    def test_zero_output_guard_refinement_reason(self):
        # zero-output guard: non-silent utterance that emitted no streaming tokens is refined
        # even with final_pass="off" (the collapse detector needs >=3 prior tokens otherwise).
        s = object.__new__(se.StatefulParakeetSession)
        s._collapse_alert = None
        s._mode = "audio"
        s._audio_buf = [np.zeros(1600, dtype=np.float32)]
        s.tokens = []
        s._raw_mel = np.ones((128, 8), dtype=np.float32)
        s.final_pass = "off"
        s.audio_s = 0.1
        self.assertEqual(s._refinement_reason(), "zero_output_guard")
        # silent audio (raw mel max below gate) is not refined
        s._raw_mel = np.full((128, 8), -20.0, dtype=np.float32)
        self.assertEqual(s._refinement_reason(), "off")
        # non-empty tokens -> ordinary final_pass="off"
        s._raw_mel = np.ones((128, 8), dtype=np.float32)
        s.tokens = [object()]
        self.assertEqual(s._refinement_reason(), "off")
        # zero-output guard applies regardless of final_pass mode (forced refine safety)
        s.tokens = []
        s.final_pass = "auto"
        self.assertEqual(s._refinement_reason(), "zero_output_guard")

    def test_make_normalizer(self):
        self.assertIsInstance(se.make_normalizer("running"), se.RunningNormalizer)
        self.assertIsInstance(se.make_normalizer("utterance"), se.UtteranceNormalizer)
        custom = se.RunningNormalizer(eps=1e-3)
        self.assertIs(se.make_normalizer(custom), custom)
        with self.assertRaises(ValueError):
            se.make_normalizer("nope")
        with self.assertRaises(TypeError):
            se.make_normalizer(object())

    def test_provisional_configs(self):
        self.assertEqual(se.DEFAULT_PROVISIONAL_CONFIG, "M8")
        self.assertEqual(set(se.PROVISIONAL_CONFIGS), {"M8", "U8"})
        m8 = se.get_provisional_config(None)
        self.assertIs(m8, se.PROVISIONAL_CONFIGS["M8"])
        self.assertEqual((m8.name, m8.core_q, m8.lookahead, m8.left_cache, m8.cache_window, m8.mask_mode),
                         ("M8", 16, 8, 128, 128, "chunk_full"))
        self.assertTrue(m8.hide_lookahead_keys)
        self.assertTrue(m8.experimental)
        self.assertIn("display-only", m8.notes)
        u8 = se.get_provisional_config("u8")
        self.assertIs(u8, se.PROVISIONAL_CONFIGS["U8"])
        self.assertFalse(u8.hide_lookahead_keys)
        self.assertEqual((u8.name, u8.core_q, u8.lookahead), ("U8", 16, 8))
        self.assertTrue(u8.experimental)
        # provisional presets are separate from committed STREAM_CONFIGS / get_stream_config
        self.assertEqual(set(se.STREAM_CONFIGS),
                         {"U24", "U16", "U24H14", "U24H", "U22H", "U20H", "U24M", "U20M"})
        with self.assertRaises(ValueError):
            se.get_stream_config("M8")
        with self.assertRaises(ValueError):
            se.get_provisional_config("M4")
        with self.assertRaises(ValueError):
            se.get_provisional_config("A0")
        with self.assertRaises(ValueError):
            se.get_provisional_config("off")
        # committed U24 config untouched
        u24 = se.get_stream_config("U24")
        self.assertEqual((u24.core_q, u24.lookahead, u24.hide_lookahead_keys, u24.experimental),
                         (16, 24, False, False))

    def test_structure_module_exports(self):
        # lightweight integration surface used by StatefulParakeetSession(structure_enabled=True)
        from frost.view import structure as st
        self.assertTrue(callable(se.blocks_to_markdown))
        self.assertIs(se.validate_structure, st.validate_structure)
        self.assertIs(se.StreamingStructuredView, st.StreamingStructuredView)
        b = se.blocks_to_markdown(st.build_structure("Hello there. How are you?"))
        self.assertEqual(b, "Hello there. How are you?")

    @staticmethod
    def _live_server_mod():
        import importlib.util
        srv_path = ROOT / "experiments" / "stateful_live_server.py"
        if not srv_path.exists():
            return None
        spec = importlib.util.spec_from_file_location("stateful_live_server_testmod", srv_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_live_server_start_request_validation(self):
        mod = self._live_server_mod()
        if mod is None:
            self.skipTest("live server not available")
        # defaults: U24, running normalizer, provisional ON with M8, final_pass auto
        err, r = mod.resolve_start_request({})
        self.assertIsNone(err)
        self.assertEqual((r["cfg"].name, r["normalizer"], r["final_pass"]), ("U24", "running", "auto"))
        self.assertEqual(r["provisional"], {"requested": True, "enabled": True, "config": "M8",
                                            "active": True, "reason": None})
        # explicit off / U8 / Off selector / lowercase config names
        err, r = mod.resolve_start_request({"provisional": False})
        self.assertIsNone(err)
        self.assertEqual(r["provisional"], {"requested": False, "enabled": False, "config": "M8",
                                            "active": False, "reason": "disabled"})
        err, r = mod.resolve_start_request({"provisional": True, "provisional_config": "u8"})
        self.assertIsNone(err)
        self.assertEqual(r["provisional"]["config"], "U8")
        self.assertTrue(r["provisional"]["enabled"])
        for off_val in ("Off", "off", "OFF"):
            err, r = mod.resolve_start_request({"provisional": True, "provisional_config": off_val})
            self.assertIsNone(err, off_val)
            self.assertEqual(r["provisional"], {"requested": False, "enabled": False, "config": "Off",
                                                "active": False, "reason": "disabled"})
        # unknown provisional config -> error
        for bad in ("M4", "A0", "", 8, None):
            err, _ = mod.resolve_start_request({"provisional_config": bad})
            self.assertIsNotNone(err, f"provisional_config={bad!r}")
            self.assertIn("provisional_config", err)
        # non-bool provisional -> error
        for bad in ("true", 1, 0, None, [], {}):
            err, _ = mod.resolve_start_request({"provisional": bad})
            self.assertIsNotNone(err, f"provisional={bad!r}")
            self.assertIn("provisional", err)
        # final_pass field: off/auto/always (case-insensitive), default auto, invalid -> error
        for fp_in, fp_out in (("off", "off"), ("OFF", "off"), ("auto", "auto"), ("Always", "always")):
            err, r = mod.resolve_start_request({"final_pass": fp_in})
            self.assertIsNone(err, fp_in)
            self.assertEqual(r["final_pass"], fp_out)
        for bad in ("sometimes", "", "true", 1, None, True, [], "on"):
            err, _ = mod.resolve_start_request({"final_pass": bad})
            self.assertIsNotNone(err, f"final_pass={bad!r}")
            self.assertIn("final_pass", err)
        # committed config validation unchanged: U16 and unknown rejected
        err, _ = mod.resolve_start_request({"config": "U16"})
        self.assertIsNotNone(err)
        self.assertIn("experimental", err.lower())
        err, _ = mod.resolve_start_request({"config": "U8"})
        self.assertIsNotNone(err)
        err, _ = mod.resolve_start_request({"normalizer": "bogus"})
        self.assertIsNotNone(err)
        # non-causal normalizer auto-disables provisional with the contract reason; final_pass still resolves
        err, r = mod.resolve_start_request({"normalizer": "utterance", "provisional": True,
                                            "provisional_config": "M8", "final_pass": "always"})
        self.assertIsNone(err)
        self.assertEqual(r["provisional"], {"requested": True, "enabled": False, "config": "M8",
                                            "active": False, "reason": "non_causal_normalizer"})
        self.assertEqual(r["final_pass"], "always")
        # live default graph opts are the mask-capable exact transforms (no nomask, linpos_pt + pre_nomask on)
        self.assertEqual(mod.DEFAULT_LIVE_GRAPH_OPTS,
                         ("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask", "conv_halo"))
        self.assertNotIn("nomask", mod.DEFAULT_LIVE_GRAPH_OPTS)
        self.assertEqual(mod.DEFAULT_LIVE_FINAL_PASS, "auto")
        # HIGH_PRIORITY_CLASS helper never raises; enable=False is a no-op
        info = mod.set_high_priority(False)
        self.assertFalse(info["set"])
        self.assertEqual(info["requested"], False)
        self.assertIn("error", info)
        if mod.os.name != "nt":
            self.assertFalse(info["supported"])

    def test_live_server_page_has_selectors_badges_and_final_events(self):
        mod = self._live_server_mod()
        if mod is None:
            self.skipTest("live server not available")
        html = mod.PAGE_HTML
        # provisional selector: M8 default / U8 / Off
        self.assertIn('id="provCfg"', html)
        self.assertIn('<option value="M8" selected>', html)
        self.assertIn('<option value="U8">', html)
        self.assertIn('<option value="Off">', html)
        self.assertNotIn('id="prov"', html)          # old checkbox replaced by the Off option
        # final pass selector: off / auto (default) / always
        self.assertIn('id="finalPass"', html)
        self.assertIn('<option value="off">', html)
        self.assertIn('<option value="auto" selected>', html)
        self.assertIn('<option value="always">', html)
        # provenance badge, streaming-text toggle, final-pass events
        for needle in ('id="provenance"', 'id="streamToggle"', 'id="streamText"',
                       "Final pass — whole-file", "Fallback — whole-file",
                       "m.type === 'final_confirm'", "m.type === 'refining'", "m.type === 'collapse_cancel'",
                       "final_pass: fp", "provisional_config: pv"):
            self.assertIn(needle, html)
        # existing page surface preserved
        for needle in ('id="fileIn"', 'id="fileBtn"', 'id="wave"', 'id="viewStruct"', 'id="tokens"',
                       'id="exportTxt"', 'id="exportMd"', 'id="exportSrt"', 'id="exportVtt"',
                       'id="structured"', 'id="caps"'):
            self.assertIn(needle, html)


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
    """Feed synthetic chunks through the detector; returns (final_alert_or_None, detector).

    Online updates run on every chunk, then ``finish()`` runs (which may cancel a provisional Z1
    alert or run the belt).  The returned alert is the detector's final ``alert``.
    """
    det = se.CollapseDetector(cfg)
    for ch in chunks:
        det.update(ch)
    det.finish(chunks)
    return det.alert, det


class TestCollapseDetector(unittest.TestCase):
    def test_defaults(self):
        cfg = se.DetectorConfig()
        self.assertEqual((cfg.gate_raw_mel_max, cfg.min_prior_tokens, cfg.zero_run_k), (-12.0, 3, 2))
        self.assertEqual((cfg.fin_w, cfg.fin_min_speech_s, cfg.fin_rate), (4, 2.0, 0.3))
        self.assertTrue(cfg.tail_cancel)                       # Z1 tail-cancelled rule is the default
        self.assertEqual((se.GATE_RAW_MEL_MAX, se.MIN_PRIOR_TOKENS, se.ZERO_RUN_K), (-12.0, 3, 2))
        self.assertEqual((se.FIN_W, se.FIN_MIN_SPEECH_S, se.FIN_RATE), (4, 2.0, 0.3))
        # ChunkResult accessors used by the detector
        ch = _det_chunk(2, 0, -0.5)
        self.assertEqual((ch.tokens_emitted, ch.zero_token, ch.speech_active), (0, True, True))
        self.assertAlmostEqual(ch.core_start_s, 2 * 1.28, places=9)
        self.assertAlmostEqual(ch.core_end_s, 3 * 1.28, places=9)
        self.assertFalse(_det_chunk(0, 0, -16.5).speech_active)   # below the -12.0 speech gate
        self.assertTrue(_det_chunk(0, 0, -11.5).speech_active)    # strictly above -12.0

    # -- Z1 tail-cancelled rule (default) -----------------------------------
    def test_z1_provisional_alert_cancelled_on_normal_blank_tail(self):
        # typical good clip: normal chunks then one speech-active zero-token tail chunk.
        # Z1 fires provisionally at that chunk; finish() cancels it (no later speech-active chunk) -> no flag.
        chunks = [_det_chunk(0, 8, -0.5), _det_chunk(1, 6, -0.6), _det_chunk(2, 0, -0.7)]
        det = se.CollapseDetector()
        alerts = [det.update(c) for c in chunks]
        self.assertEqual([i for i, a in enumerate(alerts) if a is not None], [2])   # first zero-token speech chunk
        alert = alerts[2]
        self.assertEqual(set(alert), {"chunk", "audio_end_s", "reason", "tokens_cumulative", "speech_sec",
                                      "tail_cancel", "state"})
        self.assertEqual((alert["chunk"], alert["reason"], alert["state"], alert["tail_cancel"]),
                         (2, "zero_speech_tail_cancelled", "provisional", True))
        self.assertEqual(alert["tokens_cumulative"], 14)
        self.assertTrue(det.flagged)
        self.assertFalse(det.confirmed)
        self.assertIsNone(det.finish(chunks))                # cancelled: normal blank tail -> not flagged
        self.assertFalse(det.flagged)
        self.assertIsNone(det.alert)
        self.assertEqual(det.cancelled_alert["chunk"], 2)
        self.assertEqual(det.cancelled_alert["reason"], "zero_speech_tail_cancelled")
        self.assertIsNone(det.finish(chunks))                # idempotent
        # long good clip with a final zero tail chunk
        chunks = [_det_chunk(i, 8, -0.6) for i in range(12)] + [_det_chunk(12, 0, -0.7)]
        alert, det = _simulate_detector(chunks)
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        self.assertEqual(det.cancelled_alert["chunk"], 12)
        # non-speech trailing chunks after the zero-token speech chunk do NOT confirm -> cancelled at finish
        chunks = [_det_chunk(0, 8, -0.5), _det_chunk(1, 7, -0.5), _det_chunk(2, 0, -0.5),
                  _det_chunk(3, 0, -16.5), _det_chunk(4, 0, -16.6)]
        det = se.CollapseDetector()
        online = [det.update(c) for c in chunks]
        self.assertEqual([i for i, a in enumerate(online) if a is not None], [2])
        self.assertIsNone(det.finish(chunks))
        self.assertFalse(det.flagged)
        self.assertIsNotNone(det.cancelled_alert)

    def test_z1_alert_is_one_chunk_earlier_than_legacy_zk2(self):
        # collapse-like trace: tokens then speech-active zero-token chunks
        chunks = [_det_chunk(0, 2, -0.5), _det_chunk(1, 2, -0.5), _det_chunk(2, 0, -0.5),
                  _det_chunk(3, 0, -0.6), _det_chunk(4, 0, -0.5), _det_chunk(5, 1, -0.5)]
        det = se.CollapseDetector()                          # Z1
        alerts = []
        for i, ch in enumerate(chunks):
            a = det.update(ch)
            alerts.append(a)
            if i == 2:                                       # right after the alerting chunk fires
                self.assertIsNotNone(a)
                self.assertEqual(a["state"], "provisional")
                self.assertFalse(det.confirmed)
                self.assertTrue(det.flagged)
        self.assertEqual([i for i, a in enumerate(alerts) if a is not None], [2])   # fires on 1st zero chunk
        alert = alerts[2]
        self.assertEqual(alert["reason"], "zero_speech_tail_cancelled")
        self.assertEqual(alert["chunk"], 2)
        self.assertEqual(alert["tokens_cumulative"], 4)
        self.assertAlmostEqual(alert["audio_end_s"], (2 + 1) * 1.28, places=6)
        self.assertAlmostEqual(alert["speech_sec"], 3 * 1.28, places=3)
        # chunk 3 is speech-active and later -> confirms the alert (state mutates in place)
        self.assertEqual(alert["state"], "confirmed")
        self.assertEqual(alert["confirmed_chunk"], 3)
        self.assertAlmostEqual(alert["confirmed_audio_end_s"], 4 * 1.28, places=6)
        self.assertTrue(det.confirmed)
        self.assertTrue(det.flagged)
        self.assertIs(det.alert, alert)
        self.assertIsNone(det.finish(chunks))                # confirmed alert kept; belt does not run
        self.assertTrue(det.flagged)
        self.assertEqual(det.alert["state"], "confirmed")
        self.assertIsNone(det.cancelled_alert)
        # legacy Z_K2 (tail_cancel=False) fires one chunk later with the old 5-key alert
        det_k2 = se.CollapseDetector(se.DetectorConfig(tail_cancel=False))
        alerts_k2 = [det_k2.update(ch) for ch in chunks]
        self.assertEqual([i for i, a in enumerate(alerts_k2) if a is not None], [3])   # fires on 2nd zero chunk
        alert_k2 = alerts_k2[3]
        self.assertEqual(set(alert_k2), {"chunk", "audio_end_s", "reason", "tokens_cumulative", "speech_sec"})
        self.assertEqual((alert_k2["chunk"], alert_k2["reason"], alert_k2["tokens_cumulative"]), (3, "zero_run_2", 4))
        self.assertAlmostEqual(alert_k2["audio_end_s"], (3 + 1) * 1.28, places=6)
        self.assertAlmostEqual(alert_k2["speech_sec"], 4 * 1.28, places=3)
        self.assertTrue(det_k2.flagged)
        self.assertIsNone(det_k2.finish(chunks))             # belt does not overwrite an online alert
        # Z1 and legacy Z_K2 both flag this collapse-class trace (final semantics preserved)
        self.assertTrue(det.flagged and det_k2.flagged)

    def test_z1_confirmed_by_later_speech_even_with_tokens_or_silence_gap(self):
        # alert at chunk 1; chunk 2 is silence (non-speech zero), chunk 3 is speech-active with tokens -> confirmed
        chunks = [_det_chunk(0, 5, -0.5), _det_chunk(1, 0, -0.6), _det_chunk(2, 0, -16.5),
                  _det_chunk(3, 4, -0.5), _det_chunk(4, 6, -0.5)]
        det = se.CollapseDetector()
        alerts = [det.update(c) for c in chunks]
        self.assertEqual([i for i, a in enumerate(alerts) if a is not None], [1])
        self.assertEqual(alerts[1]["chunk"], 1)
        self.assertEqual(alerts[1]["state"], "confirmed")
        self.assertEqual(alerts[1]["confirmed_chunk"], 3)
        self.assertTrue(det.confirmed)
        self.assertIsNone(det.finish(chunks))
        self.assertTrue(det.flagged)
        # late-tail: alert fires at first speech-active zero, then a later speech-active final chunk confirms
        chunks = [_det_chunk(0, 6, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5),
                  _det_chunk(3, 0, -0.5)]
        det = se.CollapseDetector()
        alerts = [det.update(c) for c in chunks]
        self.assertEqual([i for i, a in enumerate(alerts) if a is not None], [1])
        self.assertEqual(alerts[1]["state"], "confirmed")
        self.assertEqual(alerts[1]["confirmed_chunk"], 3)
        self.assertIsNone(det.finish(chunks))
        self.assertTrue(det.flagged)

    def test_z1_no_false_alarm_on_silence_short_speech_and_nonspeech(self):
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
        self.assertIsNone(det.cancelled_alert)
        # zero-token speech-active run when fewer than MIN_PRIOR_TOKENS (3) prior tokens exist is ignored
        chunks = [_det_chunk(0, 2, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -0.5)]
        det = se.CollapseDetector()
        online = [det.update(c) for c in chunks]
        self.assertTrue(all(a is None for a in online))
        self.assertIsNone(det.finish(chunks))
        self.assertFalse(det.flagged)
        self.assertIsNone(det.cancelled_alert)
        # normal good clips with speech-active zero chunks only at the final tail: cancelled, 0 FP
        for chunks in ([_det_chunk(0, 7, -0.5), _det_chunk(1, 0, -0.6)],
                       [_det_chunk(i, 6, -0.6) for i in range(10)] + [_det_chunk(10, 0, -0.7)],
                       [_det_chunk(0, 4, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5)]):
            alert, det = _simulate_detector(chunks)
            self.assertIsNone(alert, chunks)
            self.assertFalse(det.flagged)
        # legacy Z_K2: an isolated speech-active zero followed by tokens is not flagged
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 5, -0.5), _det_chunk(3, 0, -0.8)]
        alert, det = _simulate_detector(chunks, se.DetectorConfig(tail_cancel=False))
        self.assertIsNone(alert)
        self.assertFalse(det.flagged)
        # Z1 semantics for the same trace: alert at chunk 1, later speech chunk 2 confirms (kept alert)
        det_z1 = se.CollapseDetector()
        online = [det_z1.update(c) for c in chunks]
        self.assertEqual([i for i, a in enumerate(online) if a is not None], [1])
        self.assertTrue(det_z1.confirmed)
        self.assertIsNone(det_z1.finish(chunks))
        self.assertTrue(det_z1.flagged)

    def test_finish_belt_flags_low_trailing_speech_rate(self):
        # legacy Z_K2: alternating speech-active zero chunks and speech-inactive zero chunks never reach a
        # 2-run online, but the trailing 4-chunk tokens/speech-second rate is 0 -> finish belt fires
        cfg_k2 = se.DetectorConfig(tail_cancel=False)
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5),
                  _det_chunk(3, 0, -0.5), _det_chunk(4, 0, -16.5)]
        det = se.CollapseDetector(cfg_k2)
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
        # Z1: a provisional alert cancelled at finish is followed by the normal finish belt (final semantics
        # unchanged vs Z_K2).  4 speech-active 2.56 s chunks with 1 token each then a final zero-token speech
        # chunk: alert at chunk 3 (only zero chunk), cancelled at finish, belt rate 3/10.24 = 0.293 < 0.3 fires.
        chunks = [_det_chunk(0, 1, -0.5, core=32), _det_chunk(1, 1, -0.5, core=32),
                  _det_chunk(2, 1, -0.5, core=32), _det_chunk(3, 0, -0.5, core=32)]
        det = se.CollapseDetector()
        online = [det.update(c) for c in chunks]
        self.assertEqual([i for i, a in enumerate(online) if a is not None], [3])
        self.assertEqual(online[3]["reason"], "zero_speech_tail_cancelled")
        belt = det.finish(chunks)
        self.assertIsNotNone(belt)
        self.assertEqual(belt["reason"], "finish_rate_W4<0.3")
        self.assertTrue(det.flagged)
        self.assertEqual(det.cancelled_alert["chunk"], 3)
        self.assertEqual(det.alert["reason"], "finish_rate_W4<0.3")
        # below MIN_SPEECH_SEC (2.0 s) in the trailing window -> no belt flag
        chunks = [_det_chunk(0, 4, -0.5)] + [_det_chunk(i, 0, -16.5) for i in range(1, 6)]
        alert, _ = _simulate_detector(chunks, cfg_k2)
        self.assertIsNone(alert)
        # rate >= 0.3 tokens/speech-second -> no belt flag
        chunks = [_det_chunk(0, 4, -0.5), _det_chunk(1, 2, -0.5), _det_chunk(2, 2, -0.5),
                  _det_chunk(3, 0, -0.5), _det_chunk(4, 0, -16.5)]
        alert, _ = _simulate_detector(chunks, cfg_k2)
        self.assertIsNone(alert)
        # fewer than MIN_PRIOR_TOKENS total -> belt silent
        chunks = [_det_chunk(0, 2, -0.5), _det_chunk(1, 0, -0.5), _det_chunk(2, 0, -16.5),
                  _det_chunk(3, 0, -16.5), _det_chunk(4, 0, -16.5)]
        alert, _ = _simulate_detector(chunks, cfg_k2)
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
            "linear_pos_last": ([int(feeds[f"linear_pos_{k}"].shape[-1]) for k in range(se.NL)]
                                if "linear_pos_0" in feeds else None),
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


class _FakeHaloSession(_FakeBaselineSession):
    """Minimal stand-in for an ORT session built with the conv_halo option (78 inputs, no linpos)."""

    def get_inputs(self):
        names = ["audio_signal", "length", "sub_start", "attn_mask", "cache_len", "halo_scale"]
        names += [f"conv_state_{k}" for k in range(se.NL)]
        names += [f"past_key_{k}" for k in range(se.NL)]
        names += [f"past_value_{k}" for k in range(se.NL)]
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

    def _session(self, config="U24", normalizer="running", on_chunk=None, *,
                 provisional_enabled=False, provisional_config=None, on_provisional_chunk=None,
                 structure_enabled=False, final_pass=None, use_iobinding=True) -> se.StatefulParakeetSession:
        cfg = se.get_stream_config(config)
        enc = se.StatefulParakeetEncoder(
            self.enc_sess, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
            cache_window=cfg.cache_window, mask_mode=cfg.mask_mode, hide_lookahead_keys=cfg.hide_lookahead_keys,
            use_iobinding=use_iobinding, conv_halo=cfg.conv_halo,
            chunk0_lookahead=cfg.chunk0_lookahead, chunk0_conv_halo=cfg.chunk0_conv_halo)
        kw = {} if final_pass is None else {"final_pass": final_pass}
        return se.StatefulParakeetSession(
            enc, self.tdt, normalizer=normalizer, on_chunk=on_chunk,
            provisional_enabled=provisional_enabled, provisional_config=provisional_config,
            on_provisional_chunk=on_provisional_chunk, structure_enabled=structure_enabled, **kw)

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


class _FakeLiveEncoder:
    """Stand-in for StatefulParakeetEncoder in LiveSession worker tests (no ORT)."""

    def __init__(self, session, **kw):
        self.session = session
        self.left_cache = kw.get("left_cache")
        self.cache_window = kw.get("cache_window")
        self.conv_halo = kw.get("conv_halo", "none")
        self.graph_opts = ("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask", "conv_halo")
        self.iobinding_stats = {"requested": True, "enabled": True, "active": True, "calls": 1, "builds": 2,
                                "evictions": 0, "plain_calls": 0, "fallback": 0, "keys": [[40, 168]],
                                "max_keys": 2, "fallback_reason": None}
        self.cache_len = 16
        self.n_mel = 128
        self.past_len = 16


def _live_tok(piece, idx, frame):
    return se.TokenEvent(index=idx, frame=frame, token=100 + idx, piece=piece, t_s=(frame + 1) * 0.08,
                         lag_s=0.5, chunk=0, chunk_audio_ready_s=1.6)


class _FakeLiveEngineSession:
    """Minimal StatefulParakeetSession stand-in driving LiveSession's event flow in unit tests."""

    def __init__(self, encoder, tdt, *, normalizer="running", provisional_enabled=False, provisional_config=None,
                 structure_enabled=True, final_pass="off", rescue="off", scenario=None):
        self.kwargs = {"normalizer": normalizer, "provisional_enabled": provisional_enabled,
                       "provisional_config": provisional_config, "structure_enabled": structure_enabled,
                       "final_pass": final_pass, "rescue": rescue}
        self.scenario = scenario or {}
        self.final_pass = final_pass
        self.encoder = _FakeLiveEncoder(None)
        self.tdt = type("T", (), {"joins": 7})()
        self.provisional_config = None
        if provisional_enabled:
            self.provisional_config = se.get_provisional_config(provisional_config)
        self.normalizer = type("N", (), {"causal": normalizer == "running"})()
        self.audio_s = 0.0
        self.chunks_sent = 0
        self.tokens = []
        self.provisional_aborted = False
        self.provisional_abort_reason = None
        self.provisional_collapse_flagged = False
        self.provisional_collapse_alert = None
        self.provisional_stats = None
        self.fallback_elapsed_s = None
        self.fallback_stats = None
        self.collapse_flagged = False
        self.collapse_alert = None
        self.collapse_confirmed = False
        self.text = ""
        self.raw = ""
        self.stream_text_val = ""
        self.stream_raw_val = ""
        self.source = "streaming"
        self.replaced = False
        self.changed = None
        self.pending = False
        self.pending_reason = None
        self._fp = None
        self._applied = False
        self._finish_called = False

    # -- helpers ------------------------------------------------------------
    def _snapshot(self):
        blocks = se.build_structure(self.text) if self.text else []
        k = 0
        for b in blocks:
            for it in b["items"]:
                it["start_s"] = float(k)
                it["end_s"] = float(k) + 0.8
                k += 1
            b["start_s"] = b["items"][0]["start_s"]
            b["end_s"] = b["items"][-1]["end_s"]
        return {"blocks": blocks, "markdown": se.blocks_to_markdown(blocks) if blocks else "", "tail_raw": "",
                "version": 2 if self.source != "streaming" else 1, "finalized": self.text != "" or self._finish_called}

    def _set_fp(self, *, reason, applied, refined, pending, changed, elapsed=None, n_tokens=None):
        self._fp = {"mode": self.final_pass, "applied": applied, "refined": refined, "reason": reason,
                    "source": self.source, "pending": pending, "changed": changed, "dur_s": round(self.audio_s, 3),
                    "auto_min_dur_s": 6.0, "elapsed_s": elapsed, "n_tokens": n_tokens}

    @property
    def final_pass_stats(self):
        return dict(self._fp) if self._fp is not None else None

    @property
    def refinement_pending(self):
        return self.pending

    @property
    def pending_refinement_reason(self):
        return self.pending_reason

    @property
    def text_source(self):
        return self.source

    @property
    def replaced_provisional(self):
        return self.replaced

    @property
    def stream_text(self):
        return self.stream_text_val or self.text

    @property
    def stream_raw(self):
        return self.stream_raw_val or self.raw

    @property
    def provisional_text(self):
        return self.stream_text_val or self.text

    # -- worker API -----------------------------------------------------------
    def feed_audio(self, samples, sample_rate=16000):
        self.audio_s += len(samples) / 16000.0
        self._finish_called = False
        chunks = []
        prov_chunks = []
        class _R:
            pass
        r = _R()
        r.audio_s = self.audio_s
        r.collapse_alert = None
        r.provisional_alert = None
        r.chunks = chunks
        r.provisional_chunks = prov_chunks
        if self.chunks_sent == 0:
            self.chunks_sent = 1
            toks = [_live_tok("▁hello", 0, 0), _live_tok("▁world", 1, 2)]
            self.tokens = list(toks)
            self.text = "hello world"
            self.raw = "▁hello▁world"
            self.stream_text_val = self.text
            self.stream_raw_val = self.raw
            ch = se.ChunkResult(chunk=0, frames=np.zeros((16, 1024), np.float32), core=16, T_new=40, sub_start=0,
                                cache_len_before=0, cache_len_after=16, pos_core=0, T_total=40,
                                window_start_mel=0, window_end_mel=320, window_mel=320, audio_ready_s=3.2,
                                masked_frac=0.0, enc_s=0.15, dec_s=0.02, tokens=toks, emitted_before=0,
                                emitted_after=16, raw_mel_max=-0.5, tokens_cumulative=2, joiner={"n_joins": 16})
            chunks.append(ch)
        return r

    def finish(self, *, defer_refinement=False):
        self._finish_called = True
        class _F:
            pass
        f = _F()
        f.chunks = []
        f.audio_s = self.audio_s
        f.text = self.text
        f.raw = self.raw
        f.text_source = self.source
        f.replaced_provisional = self.replaced
        f.provisional_text = (self.stream_text_val or self.text) if self.source != "streaming" else None
        f.collapse_alert = self.collapse_alert
        f.collapse_cancelled = bool(self.scenario.get("collapse_cancel"))
        f.collapse_cancelled_alert = ({"chunk": 1, "audio_end_s": 2.56, "reason": "zero_speech_tail_cancelled",
                                       "tokens_cumulative": 5, "speech_sec": 2.56, "tail_cancel": True,
                                       "state": "provisional"} if f.collapse_cancelled else None)
        f.fallback_elapsed_s = None
        if self.scenario.get("collapse_fallback"):
            self.collapse_flagged = True
            self.collapse_alert = {"chunk": 2, "audio_end_s": 3.84, "reason": "zero_speech_tail_cancelled",
                                   "tokens_cumulative": 5, "speech_sec": 3.84, "tail_cancel": True, "state": "confirmed"}
            self.pending = True
            self.pending_reason = "collapse_fallback"
            self._set_fp(reason="collapse_fallback", applied=False, refined=False, pending=True, changed=None)
        elif self.scenario.get("collapse_cancel"):
            self.collapse_flagged = False
            self.collapse_alert = None
            self._set_fp(reason=self.scenario.get("cancel_mode_reason", "auto_skip"), applied=False, refined=False,
                         pending=False, changed=None)
        elif self.scenario.get("final_pass_pending"):
            self.pending = True
            self.pending_reason = self.scenario["final_pass_pending"]
            self._set_fp(reason=self.pending_reason, applied=False, refined=False, pending=True, changed=None)
        else:
            self._set_fp(reason=self.scenario.get("reason", "off"), applied=False, refined=False, pending=False,
                         changed=None)
        f.final_pass = self.final_pass_stats
        return f

    def apply_pending_refinement(self):
        if not self.pending:
            return False
        reason = self.pending_reason
        self.pending = False
        self.pending_reason = None
        self._applied = True
        self._finish_called = True
        if reason == "collapse_fallback":
            self.source = "fallback_whole"
            self.text = "hello there world"
            self.raw = "▁hello▁there▁world"
            self.replaced = True
            self.changed = True
            self.fallback_elapsed_s = 0.42
            self.fallback_stats = {"n_tokens": 3, "frames": 40, "mel_frames": 320, "elapsed_s": 0.42,
                                   "source": "fallback_whole"}
            self._set_fp(reason="collapse_fallback", applied=False, refined=True, pending=False, changed=True,
                         elapsed=0.42, n_tokens=3)
        else:
            self.source = "final_pass_whole"
            if self.scenario.get("final_pass_changed", True):
                self.text = "hello there world"
                self.raw = "▁hello▁there▁world"
                self.changed = True
            else:
                self.changed = False
            self.replaced = bool(self.changed)
            self.fallback_elapsed_s = 0.37
            self.fallback_stats = {"n_tokens": len(self.tokens), "frames": 40, "mel_frames": 320, "elapsed_s": 0.37,
                                   "source": "final_pass_whole"}
            self._set_fp(reason=reason, applied=True, refined=True, pending=False, changed=self.changed,
                         elapsed=0.37, n_tokens=len(self.tokens))
        return True

    def _structure_snapshot(self):
        return self._snapshot()

    # -- used by final_event / stats -----------------------------------------
    collapse_alert = None


class TestLiveServerWorkerEvents(unittest.TestCase):
    """LiveSession worker event flow with a fake engine session (fast, no ORT)."""

    def _run_live(self, scenario, *, req=None, provisional="M8", final_pass="always"):
        spec = __import__("importlib.util").util.spec_from_file_location(
            "stateful_live_server_worker_test", ROOT / "experiments" / "stateful_live_server.py")
        mod = __import__("importlib.util").util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        captured = {}

        def factory(encoder, tdt, **kw):
            s = _FakeLiveEngineSession(encoder, tdt, scenario=scenario, **kw)
            captured["kwargs"] = kw
            captured["sess"] = s
            return s

        mod.ENGINE["enc_sess"] = object()
        mod.ENGINE["tdt"] = object()
        with mock.patch.object(mod, "StatefulParakeetEncoder", _FakeLiveEncoder), \
                mock.patch.object(mod, "StatefulParakeetSession", factory):
            req = req or {}
            err, resolved = mod.resolve_start_request(dict({
                "provisional": provisional != "Off", "provisional_config": provisional, "final_pass": final_pass}, **req))
            self.assertIsNone(err, err)
            ls = mod.LiveSession("sidtest", resolved["cfg"], resolved["normalizer"],
                                 provisional_info=resolved["provisional"], final_pass=resolved["final_pass"])
            ls.start()
            ls.push_audio(b"\x00\x00" * 1600, 16000)
            ls.request_stop()
            ls.thread.join(timeout=10.0)
            self.assertFalse(ls.thread.is_alive())
            evs = []
            while True:
                ev, closed = ls.events.get(timeout=2.0)
                if ev is not None:
                    evs.append(ev)
                elif closed:
                    break
        return mod, evs, captured

    def test_final_pass_changed_emits_final_refining_final_replace(self):
        mod, evs, cap = self._run_live({"final_pass_pending": "always", "final_pass_changed": True}, final_pass="always")
        tp = [e["type"] for e in evs]
        self.assertEqual(tp, ["started", "commit", "final", "refining", "final_replace", "done"])
        self.assertEqual(cap["kwargs"]["final_pass"], "always")
        started, commit, fin, ref, rep = evs[:5]
        self.assertEqual(started["final_pass"], "always")
        self.assertEqual(started["graph_opts"],
                         ["linpos_cache", "linpos_pt", "dw_exact", "pre_nomask", "conv_halo"])
        self.assertTrue(started["iobinding"]["active"])
        self.assertEqual(commit["tokens"][0]["piece"], "▁hello")
        self.assertEqual(fin["text"], "hello world")
        self.assertEqual(fin["text_source"], "streaming")
        self.assertTrue(fin["final_pass"]["pending"])
        self.assertEqual(fin["final_pass"]["mode"], "always")
        self.assertIn("exports", fin)
        self.assertEqual(ref["mode"], "always")
        self.assertEqual(ref["reason"], "always")
        self.assertEqual(ref["text_source"], "final_pass_whole")
        self.assertEqual(ref["stream_text"], "hello world")
        self.assertEqual(rep["text"], "hello there world")
        self.assertEqual(rep["raw"], "▁hello▁there▁world")
        self.assertEqual(rep["text_source"], "final_pass_whole")
        self.assertEqual(rep["stream_text"], "hello world")
        self.assertEqual(rep["stream_raw"], "▁hello▁world")
        self.assertTrue(rep["replaced"])
        self.assertTrue(rep["changed"])
        self.assertEqual(rep["replaced_commits"], 1)
        self.assertEqual(rep["replaced_tokens"], 2)
        self.assertEqual(rep["fallback_elapsed_s"], 0.37)
        self.assertEqual(rep["final_pass"]["mode"], "always")
        self.assertEqual((rep["final_pass"]["reason"], rep["final_pass"]["applied"], rep["final_pass"]["refined"],
                          rep["final_pass"]["pending"]), ("always", True, True, False))
        self.assertEqual(rep["stats"]["text_source"], "final_pass_whole")
        self.assertEqual(rep["stats"]["final_pass"]["reason"], "always")
        self.assertEqual(rep["exports"]["txt"].strip(), "hello there world")
        self.assertTrue(rep["exports"]["vtt"].startswith("WEBVTT"))
        self.assertIn("-->", rep["exports"]["srt"])
        self.assertEqual(rep["structured"]["markdown"], rep["structured_markdown"])
        self.assertTrue(rep["structured"]["finalized"])

    def test_final_pass_identical_text_emits_final_confirm(self):
        mod, evs, cap = self._run_live({"final_pass_pending": "always", "final_pass_changed": False}, final_pass="always")
        tp = [e["type"] for e in evs]
        self.assertEqual(tp, ["started", "commit", "final", "refining", "final_confirm", "done"])
        fin, ref, conf = evs[2], evs[3], evs[4]
        self.assertEqual(conf["text"], "hello world")
        self.assertEqual(conf["text_source"], "final_pass_whole")
        self.assertEqual(conf["stream_text"], "hello world")
        self.assertFalse(conf["replaced"])
        self.assertFalse(conf["changed"])
        self.assertEqual(conf["final_pass"]["changed"], False)
        self.assertTrue(conf["final_pass"]["applied"])
        self.assertEqual(conf["exports"]["txt"].strip(), "hello world")
        self.assertEqual(conf["structured"]["markdown"], conf["structured_markdown"])

    def test_collapse_fallback_single_final_replace_no_double_refine(self):
        mod, evs, cap = self._run_live({"collapse_fallback": True}, final_pass="always")
        tp = [e["type"] for e in evs]
        self.assertEqual(tp, ["started", "commit", "final_replace", "done"])   # no final / refining / second refine
        rep = evs[2]
        self.assertEqual(rep["text"], "hello there world")
        self.assertEqual(rep["text_source"], "fallback_whole")
        self.assertEqual(rep["provisional_text"], "hello world")
        self.assertEqual(rep["stream_text"], "hello world")
        self.assertEqual(rep["alert"]["reason"], "zero_speech_tail_cancelled")
        self.assertEqual(rep["alert"]["state"], "confirmed")
        self.assertEqual(rep["final_pass"]["reason"], "collapse_fallback")
        self.assertFalse(rep["final_pass"]["applied"])
        self.assertTrue(rep["final_pass"]["refined"])
        self.assertEqual(rep["replaced_commits"], 1)
        self.assertTrue(rep["replaced"])
        self.assertEqual(cap["sess"]._applied, True)          # refinement ran exactly once
        self.assertEqual(rep["exports"]["txt"].strip(), "hello there world")

    def test_collapse_cancel_event_then_streaming_final(self):
        mod, evs, cap = self._run_live({"collapse_cancel": True}, provisional="Off", final_pass="auto")
        tp = [e["type"] for e in evs]
        self.assertEqual(tp, ["started", "commit", "collapse_cancel", "final", "done"])
        cc = evs[2]
        self.assertEqual(cc["reason"], "tail_cancelled")
        self.assertEqual(cc["alert"]["reason"], "zero_speech_tail_cancelled")
        fin = evs[3]
        self.assertEqual(fin["text_source"], "streaming")
        self.assertEqual(fin["stats"]["collapse_flagged"], False)
        self.assertEqual(fin["stats"]["collapse_cancelled"], True)
        self.assertEqual(cap["sess"]._applied, False)
        self.assertNotIn("provisional_update", tp)

    def test_provisional_off_and_auto_skip_final(self):
        mod, evs, cap = self._run_live({"reason": "auto_skip"}, provisional="Off", final_pass="auto")
        tp = [e["type"] for e in evs]
        self.assertEqual(tp, ["started", "commit", "final", "done"])
        self.assertEqual(evs[0]["provisional"]["config"], "Off")
        self.assertFalse(evs[0]["provisional"]["enabled"])
        self.assertEqual(evs[0]["provisional"]["reason"], "disabled")
        fin = evs[2]
        self.assertEqual(fin["text_source"], "streaming")
        self.assertEqual(fin["final_pass"]["mode"], "auto")
        self.assertEqual(fin["final_pass"]["reason"], "auto_skip")
        self.assertFalse(fin["final_pass"]["pending"])
        self.assertEqual(fin["final_pass"]["applied"], False)


class TestRelPosTrim(unittest.TestCase):
    """Fast unit tests for wave-12 runner-side rel-pos column trim (no model files needed)."""

    @staticmethod
    def _arr(T_total: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((1, 8, 128, 2 * T_total - 1)).astype(np.float32)

    def test_needed_relpos_cols_and_trimmer_ratio_cache(self):
        # the rel-shift chain reads only M = T_total + E - 1 of the T_rel = 2*T_total - 1 columns
        self.assertEqual(se.needed_relpos_cols(168, 40), 207)
        self.assertEqual(se.needed_relpos_cols(40, 40), 79)       # == T_rel (first chunk: no trim)
        for T_total, E in ((40, 40), (56, 40), (72, 40), (104, 40), (168, 40), (168, 9)):
            self.assertEqual(se.needed_relpos_cols(T_total, E), T_total + E - 1)
            self.assertLessEqual(se.needed_relpos_cols(T_total, E), 2 * T_total - 1)

        t = se.LinPosTrimmer()                                    # trim_ratio 0.70, max_entries 2
        self.assertEqual((t.trim_ratio, t.max_arrays), (0.70, 2 * se.NL))
        # first chunk M == T_rel, ramp T_total=72 E=40 (111/143 = 0.776 > 0.70): untouched, no copy
        a40, a72 = self._arr(40), self._arr(72)
        self.assertIs(t.trim_array(a40, 40, 40), a40)
        self.assertIs(t.trim_array(a72, 72, 40), a72)
        self.assertEqual((t.stats["untrimmed"], t.stats["copies"], t.cache_bytes()), (2, 0, 0))
        # force=True trims a ramp chunk anyway (diagnostics): contiguous bit-exact prefix copy
        forced = t.trim_array(a72, 72, 40, force=True)
        self.assertEqual(forced.shape, (1, 8, 128, 111))
        self.assertTrue(forced.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(forced, a72[..., :111])
        # steady T_total=168 E=40: M/T_rel = 207/335 = 0.618 <= 0.70 -> cached contiguous copy
        a168 = self._arr(168, seed=3)
        out = t.trim_array(a168, 168, 40)
        self.assertEqual((out.shape, out.dtype), ((1, 8, 128, 207), np.float32))
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertIsNot(out, a168)
        np.testing.assert_array_equal(out, a168[..., :207])
        self.assertEqual((t.stats["trimmed"], t.stats["copies"]), (2, 2))
        self.assertEqual(t.stats["copy_bytes"], forced.nbytes + out.nbytes)
        self.assertEqual(t.cache_bytes(), forced.nbytes + out.nbytes)
        # repeated steady chunk: LRU hit returns the same trimmed array without copying
        self.assertIs(t.trim_array(a168, 168, 40), out)
        self.assertEqual((t.stats["copies"], t.stats["hits"], t.stats["trimmed"]), (2, 1, 2))
        # already-trimmed input (width M) is passed through untouched
        self.assertIs(t.trim_array(out, 168, 40), out)
        self.assertEqual(t.stats["already_trimmed"], 1)

    def test_trimmer_lifetime_identity_guard_lru_and_errors(self):
        t = se.LinPosTrimmer(max_entries=1)
        a = self._arr(168, seed=1)
        T_rel, M = 2 * 168 - 1, se.needed_relpos_cols(168, 40)
        out = t.trim_array(a, 168, 40)
        # stale entry under the same (address, T_rel, M) key for a different array object must not be served
        stale = np.zeros_like(out)
        key = (int(a.ctypes.data), T_rel, M)
        t._cache[key] = (a[..., :M].copy(), stale)
        t._cache.move_to_end(key)
        fresh = t.trim_array(a, 168, 40)
        self.assertIsNot(fresh, stale)
        np.testing.assert_array_equal(fresh, a[..., :M])
        self.assertEqual(t.stats["copies"], 2)
        # LRU holds at most max_entries*NL arrays; evicted sources are re-copied, recent ones hit
        t2 = se.LinPosTrimmer(max_entries=1)
        arrs = [self._arr(168, seed=i) for i in range(se.NL + 2)]
        outs = [t2.trim_array(x, 168, 40) for x in arrs]
        self.assertEqual(t2.cache_bytes(), se.NL * fresh.nbytes)
        self.assertEqual(t2.stats["copies"], se.NL + 2)
        self.assertIs(t2.trim_array(arrs[-1], 168, 40), outs[-1])
        self.assertEqual(t2.stats["hits"], 1)
        again = t2.trim_array(arrs[0], 168, 40)                   # evicted -> copy again, still bit-exact
        self.assertEqual(t2.stats["copies"], se.NL + 3)
        np.testing.assert_array_equal(again, arrs[0][..., :M])
        with self.assertRaises(ValueError):
            t2.trim_array(a, 168, 0)                              # E < 1
        with self.assertRaises(ValueError):
            t2.trim_array(a, 5, 6)                                # T_total < E
        with self.assertRaises(ValueError):
            t2.trim_array(np.zeros((1, 8, 128, 10), np.float32), 168, 40)   # neither T_rel nor M
        with self.assertRaises(ValueError):
            t2.trim_array(np.zeros((1, T_rel, 1024), np.float32), 168, 40)  # plain linpos_cache layout
        with self.assertRaises(ValueError):
            t2.trim_array(self._arr(168).astype(np.float64), 168, 40)       # non-float32 layout

    def test_encoder_enables_trim_only_for_4d_linpos_pt_inputs(self):
        class _Info:
            def __init__(self, name, shape=()):
                self.name, self.shape = name, shape

        class _FakeCache:
            def __init__(self, pretranspose):
                self.pretranspose = pretranspose

            def set_pin_policy(self, base, mod):
                pass

            def get_with_timing(self, T_total):  # pragma: no cover - constructor check only
                raise NotImplementedError

        class _FakeLinposSession:
            def __init__(self, pretranspose):
                self._pt = pretranspose
                self._frost_core_q = 16
                self._frost_graph_opts = (("linpos_cache", "linpos_pt", "dw_exact", "nomask") if pretranspose
                                          else ("linpos_cache", "dw_exact"))
                self._frost_linpos_cache = _FakeCache(pretranspose)

            def get_inputs(self):
                names = ["audio_signal", "length", "sub_start", "attn_mask", "cache_len"]
                names += [f"conv_state_{k}" for k in range(se.NL)]
                names += [f"past_key_{k}" for k in range(se.NL)]
                names += [f"past_value_{k}" for k in range(se.NL)]
                ins = [_Info(n) for n in names]
                shape = (1, 8, 128, "T_rel") if self._pt else (1, "T_rel", 1024)
                ins += [_Info(f"linear_pos_{k}", shape) for k in range(se.NL)]
                return ins

            def get_outputs(self):
                names = ["outputs", "encoded_lengths"]
                names += [f"conv_state_next_{k}" for k in range(se.NL)]
                names += [f"present_key_{k}" for k in range(se.NL)]
                names += [f"present_value_{k}" for k in range(se.NL)]
                return [_Info(n) for n in names]

        enc_pt = se.StatefulParakeetEncoder(_FakeLinposSession(True), use_iobinding=False)
        self.assertTrue(enc_pt.linpos_pretransposed)
        self.assertTrue(enc_pt._relpos_trim_enabled)
        self.assertIsInstance(enc_pt._relpos_trimmer, se.LinPosTrimmer)
        self.assertTrue(enc_pt.relpos_trim_stats["enabled"])
        # plain linpos_cache graph ([1, T_rel, 1024], no linpos_pt): trimmer disabled / not allocated
        enc_plain = se.StatefulParakeetEncoder(_FakeLinposSession(False), use_iobinding=False)
        self.assertFalse(enc_plain.linpos_pretransposed)
        self.assertFalse(enc_plain._relpos_trim_enabled)
        self.assertIsNone(enc_plain._relpos_trimmer)
        self.assertFalse(enc_plain.relpos_trim_stats["enabled"])
        self.assertEqual(enc_plain.relpos_trim_stats["trimmed"], 0)


class TestGraphTransformsAndFinalPassHelpers(unittest.TestCase):
    """Fast normalization helpers for wave-10 graph_opts / final_pass (no model files needed)."""

    def test_graph_opts_canonicalization_and_linpos_pt_dependency(self):
        self.assertEqual(se.DEFAULT_GRAPH_OPTS, ("linpos_cache", "linpos_pt", "dw_exact", "nomask", "pre_nomask"))
        self.assertEqual(se._normalize_graph_opts("pre_nomask+linpos_pt+linpos_cache+dw_exact+nomask"),
                         se.DEFAULT_GRAPH_OPTS)
        self.assertEqual(se._normalize_graph_opts("linpos_cache+dw_exact+nomask"),
                         ("linpos_cache", "dw_exact", "nomask"))
        self.assertEqual(se._normalize_graph_opts("pre_nomask"), ("pre_nomask",))
        with self.assertRaises(ValueError):
            se._normalize_graph_opts("linpos_pt")
        with self.assertRaises(ValueError):
            se._normalize_graph_opts("linpos_pt+dw_exact")
        self.assertEqual(se.PRE_ENCODE_MASK_MULS,
                         ("Mul_7", "Mul_9", "Mul_13", "Mul_15", "Mul_17", "Mul_21", "Mul_23", "Mul_25"))
        # cache filenames are keyed by the canonical graph_opts (new default differs from old default)
        from pathlib import Path
        src = Path(se.__file__)          # any existing file: _cache_file keys on size + mtime_ns
        f_old = se._cache_file("cache", 16, src, se._normalize_graph_opts("linpos_cache+dw_exact+nomask"))
        f_new = se._cache_file("cache", 16, src, se.DEFAULT_GRAPH_OPTS)
        f_ref = se._cache_file("cache", 16, src, ())
        self.assertNotEqual(f_old.name, f_new.name)
        self.assertNotEqual(f_ref.name, f_new.name)
        self.assertTrue(f_ref.name.startswith("stateful_encoder_la16_base_"))
        self.assertIn("_la16_g", f_new.name)

    def test_halo_mode_and_graph_opt_helpers(self):
        self.assertEqual(se.HALO_MODES, ("none", "mean", "mean_tailgate"))
        self.assertEqual(se.DEFAULT_HALO_MODE, "none")
        self.assertEqual(se.normalize_halo_mode(None), "none")
        self.assertEqual(se.normalize_halo_mode(" MEAN_TAILGATE "), "mean_tailgate")
        self.assertEqual(se.normalize_halo_mode("tailgate"), "mean_tailgate")
        self.assertEqual(se.normalize_halo_mode("mean_tail"), "mean_tailgate")
        self.assertEqual(se.normalize_halo_mode("off"), "none")
        self.assertEqual(se.normalize_halo_mode("halo"), "mean")
        for bad in ("blend", "", "pred", 1, True, []):
            with self.assertRaises(ValueError):
                se.normalize_halo_mode(bad)
        self.assertEqual(se._normalize_graph_opts("conv_halo"), ("conv_halo",))
        self.assertEqual(se._normalize_graph_opts("halo+pre_nomask+nomask+dw+linpos_pt+linpos"),
                         se.DEFAULT_GRAPH_OPTS + ("conv_halo",))
        # wave-11 presets (opt-in; default config stays U24 until full-set validation)
        self.assertEqual(se.DEFAULT_CONFIG, "U24")
        for name, A, mode in (("U24H", 24, "mean_tailgate"), ("U20H", 20, "mean_tailgate"),
                              ("U22H", 22, "mean_tailgate"),
                              ("U24M", 24, "mean"), ("U20M", 20, "mean")):
            cfg = se.get_stream_config(name)
            self.assertEqual((cfg.core_q, cfg.lookahead, cfg.left_cache, cfg.cache_window, cfg.conv_halo),
                             (16, A, 128, 128, mode))
        from pathlib import Path
        src = Path(se.__file__)
        self.assertNotEqual(se._cache_file("cache", 16, src, se.DEFAULT_GRAPH_OPTS).name,
                            se._cache_file("cache", 16, src, se.DEFAULT_GRAPH_OPTS + ("conv_halo",)).name)
        # constructor contracts (no ORT): halo mode accepted only with the halo graph input
        enc = se.StatefulParakeetEncoder(_FakeHaloSession(), conv_halo="mean")
        self.assertEqual((enc.conv_halo, enc._has_halo_graph, len(enc.in_names)), ("mean", True, 78))
        enc_tg = se.StatefulParakeetEncoder(_FakeHaloSession(), conv_halo="mean_tailgate")
        self.assertEqual(enc_tg.conv_halo, "mean_tailgate")
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(_FakeHaloSession(), conv_halo="blend")
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(_FakeBaselineSession(), conv_halo="mean")
        with self.assertRaises(ValueError):
            se.StatefulParakeetEncoder(_FakeBaselineSession(), conv_halo="mean_tailgate")

    def test_rescue_normalization_and_state_helpers(self):
        from types import SimpleNamespace
        self.assertEqual(se.RESCUE_MODES, ("off", "rewind", "auto"))
        self.assertEqual(se.normalize_rescue(None), "auto")
        for val, exp in (("off", "off"), ("OFF", "off"), ("rewind", "rewind"), (" auto ", "auto"),
                         ("on", "rewind"), (True, "rewind"), (False, "off")):
            self.assertEqual(se.normalize_rescue(val), exp)
        for bad in ("", "sometimes", 1, 0, [], {}):
            with self.assertRaises(ValueError):
                se.normalize_rescue(bad)
        # per-chunk conv-halo policy on a halo-capable session (contract only; no ORT run)
        enc = se.StatefulParakeetEncoder(_FakeHaloSession(), conv_halo="none")
        seen = []
        enc.set_chunk_halo_policy(lambda ci: (seen.append(ci) or ("mean" if ci in (2, 3) else None)))
        enc.n_chunks = 2
        self.assertEqual(enc._halo_mode_for_chunk(), "mean")
        enc.n_chunks = 4
        self.assertEqual(enc._halo_mode_for_chunk(), "none")
        self.assertEqual(seen, [2, 4])
        enc.set_chunk_halo_policy(None)
        self.assertEqual(enc._halo_mode_for_chunk(), "none")
        with self.assertRaises(TypeError):
            enc.set_chunk_halo_policy(123)
        class _NoHalo77Session(_FakeBaselineSession):
            def get_inputs(self):
                return [i for i in super().get_inputs() if not i.name.startswith("linear_pos_")]
        enc_bad = se.StatefulParakeetEncoder(_NoHalo77Session(), conv_halo="none")
        enc_bad.set_chunk_halo_policy(lambda ci: "mean")
        with self.assertRaises(ValueError):
            enc_bad._halo_mode_for_chunk()
        # CollapseDetector snapshot/restore reproduces the same confirmation trajectory
        det = se.CollapseDetector()
        def ck(i, tok, speech=True):
            return SimpleNamespace(chunk=i, core=16, core_end_s=(i + 1) * 1.28,
                                   tokens_emitted=tok, speech_active=speech)
        det.update(ck(0, 5)); det.update(ck(1, 4)); det.update(ck(2, 0))
        self.assertIsNotNone(det.alert)
        self.assertFalse(det.confirmed)
        st = det.snapshot_state()
        det.update(ck(3, 2))
        self.assertTrue(det.confirmed)
        det.restore_state(st)
        self.assertFalse(det.confirmed)
        self.assertEqual(det.alert["chunk"], 2)
        self.assertEqual(det.alert["state"], "provisional")
        det.update(ck(3, 2))
        self.assertTrue(det.confirmed)
        self.assertEqual(det.alert["state"], "confirmed")
        # session helper methods on a bare instance (no model / ORT)
        s = se.StatefulParakeetSession.__new__(se.StatefulParakeetSession)
        s._rescue_enabled = True
        s._rescue_count = 0
        s._rescue_active_from = 0
        self.assertIsNone(s._rescue_halo_policy(0))
        s._rescue_count = 1
        s._rescue_active_from = 3
        self.assertIsNone(s._rescue_halo_policy(2))
        self.assertEqual(s._rescue_halo_policy(3), "mean")
        s._rescue_snaps = {0: {"key": 0}, 2: {"key": 2}, 4: {"key": 4}}
        self.assertEqual(s._rescue_find_snap(3), {"key": 2})
        self.assertEqual(s._rescue_find_snap(0), {"key": 0})
        self.assertIsNone(s._rescue_find_snap(-1))
        def ch(i, n, speech=True):
            return SimpleNamespace(chunk=i, core=16, tokens=[0] * n, speech_active=speech)
        s.tokens = [1] * 5
        s._chunks = [ch(0, 5), ch(1, 0), ch(2, 4)]
        self.assertEqual(s._rescue_validate_final(), (True, ""))     # interior single zero + recovery accepted
        s._chunks = [ch(0, 5), ch(1, 0), ch(2, 0)]
        ok, reason = s._rescue_validate_final()
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("trailing_zero_run_"), reason)
        # trailing silence zeros (speech_active False) are not a collapse
        s._chunks = [ch(0, 5), ch(1, 0, False), ch(2, 0, False)]
        self.assertEqual(s._rescue_validate_final(), (True, ""))
        # finish rate belt
        s.tokens = [1]
        s._chunks = [ch(0, 0), ch(1, 0), ch(2, 0), ch(3, 1)]
        ok, reason = s._rescue_validate_final()
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("finish_rate_"), reason)
        # zero tokens always fails
        s.tokens = []
        s._chunks = [ch(0, 0)]
        self.assertEqual(s._rescue_validate_final(), (False, "zero_tokens"))

    def test_final_pass_mode_normalization(self):
        self.assertEqual(se.FINAL_PASS_MODES, ("off", "auto", "always", "smart", "digit"))
        self.assertEqual(se.DEFAULT_FINAL_PASS, "off")
        self.assertEqual(se.FINAL_PASS_AUTO_MIN_DUR_S, 6.0)
        self.assertEqual(se.normalize_final_pass(None), "off")
        for val, exp in (("off", "off"), ("AUTO", "auto"), (" always ", "always"), ("Smart", "smart"), ("DIGIT", "digit")):
            self.assertEqual(se.normalize_final_pass(val), exp)
        # aligned Welford block schedules for U20H/U22H first windows
        r = se.RunningNormalizer()
        self.assertEqual((r._align_boundaries, r._align_base), ((128, 192, 256, 320), 320))
        r.set_encoder_geometry(16, 20)
        self.assertEqual((r._align_boundaries, r._align_base), ((128, 192, 256, 288), 288))
        self.assertEqual([r._next_boundary(x) for x in (0, 127, 128, 192, 256, 287, 288, 289, 415)],
                         [128, 128, 192, 256, 288, 288, 416, 416, 416])
        r.set_encoder_geometry(16, 22)
        self.assertEqual((r._align_boundaries, r._align_base), ((128, 192, 256, 304), 304))
        self.assertEqual(r._next_boundary(303), 304)
        r.set_encoder_geometry(16, 24)
        self.assertEqual((r._align_boundaries, r._align_base), ((128, 192, 256, 320), 320))
        # smart final-pass gate reasons (no model needed)
        from types import SimpleNamespace
        s = se.StatefulParakeetSession.__new__(se.StatefulParakeetSession)
        s._collapse_alert = None; s._mode = "audio"; s._audio_buf = [np.zeros(1, dtype=np.float32)]
        s.tokens = [1]; s._raw_mel = np.ones((se.N_MELS, 1), dtype=np.float32); s.final_pass = "smart"
        s.tdt = SimpleNamespace(text="hello world")
        s.audio_s = 5.0
        self.assertEqual(s._refinement_reason(), "smart_skip")
        s.tdt = SimpleNamespace(text="revenue rose 5 percent")
        self.assertEqual(s._refinement_reason(), "smart_digit")
        s.tdt = SimpleNamespace(text="hello world"); s.audio_s = 6.5
        self.assertEqual(s._refinement_reason(), "auto_duration")
        # digit gate: digits only, no duration arm (finance/long-chunk profile)
        s.final_pass = "digit"
        s.tdt = SimpleNamespace(text="hello world"); s.audio_s = 20.0
        self.assertEqual(s._refinement_reason(), "digit_skip")
        s.tdt = SimpleNamespace(text="revenue rose 5 percent")
        self.assertEqual(s._refinement_reason(), "digit_gate")
        s.final_pass = "off"
        self.assertEqual(s._refinement_reason(), "off")
        for bad in ("on", "", "sometimes", True, False, 1, 0, [], {}):
            with self.assertRaises(ValueError):
                se.normalize_final_pass(bad)


@unittest.skipUnless(MODEL_OK, "parakeet06b-v2 model not available")
class TestGraphTransformsStructure(unittest.TestCase):
    """Static verification of the wave-9/10 exact graph transforms (no ORT session; builds models in memory)."""

    def _build(self, graph_opts):
        m, extras = se._build_patched_model_ex(lookahead_q=16, check=False, graph_opts=graph_opts)
        return m, extras

    def test_linpos_pt_and_pre_nomask_transform_graphs(self):
        import onnx
        # legacy default (linpos_cache + dw_exact + nomask, no linpos_pt / pre_nomask): 5579 nodes
        m_old, ex_old = self._build(("linpos_cache", "dw_exact", "nomask"))
        g = m_old.graph
        names = {n.name for n in g.node}
        self.assertEqual((len(g.node), len(g.input), len(g.output)), (5579, 101, 74))
        self.assertEqual(ex_old["graph_opts"], ("linpos_cache", "dw_exact", "nomask"))
        lp0 = next(i for i in g.input if i.name == "linear_pos_0")
        self.assertEqual(len(lp0.type.tensor_type.shape.dim), 3)        # [1, T_rel, 1024]
        for k in range(se.NL):
            self.assertIn(f"/layers.{k}/self_attn/Reshape_3", names)
            self.assertIn(f"/layers.{k}/self_attn/Transpose_3", names)
        self.assertIn("/pre_encode/conv/Mul_7", names)
        del m_old, g, names, ex_old
        gc.collect()
        # new default: linpos_pt (-195 nodes) + pre_nomask (-370 nodes) => 5007 nodes, bit-exact transforms
        m_new, ex_new = self._build(se.DEFAULT_GRAPH_OPTS)
        g = m_new.graph
        names = {n.name for n in g.node}
        self.assertEqual((len(g.node), len(g.input), len(g.output)), (5007, 101, 74))
        self.assertEqual(ex_new["graph_opts"], se.DEFAULT_GRAPH_OPTS)
        lp0 = next(i for i in g.input if i.name == "linear_pos_0")
        dims = lp0.type.tensor_type.shape.dim
        self.assertEqual([d.dim_value for d in dims[:3]], [1, 8, 128])    # [1, 8, 128, T_rel]
        self.assertEqual(dims[3].dim_param, "T_rel")
        for k in range(se.NL):
            self.assertNotIn(f"/layers.{k}/self_attn/Reshape_3", names)
            self.assertNotIn(f"/layers.{k}/self_attn/Transpose_3", names)
            mm = next(n for n in g.node if n.name == f"/layers.{k}/self_attn/MatMul")
            self.assertEqual(list(mm.input)[1], f"linear_pos_{k}")      # rel-pos MatMul consumes the cache directly
        # layer-0 Shape_1 -> Gather_1 -> 24x Unsqueeze -> Concat shape chain (for Reshape_3) is dead and pruned
        self.assertNotIn("/layers.0/self_attn/Shape_1", names)
        self.assertTrue(not any(n.name.startswith("/layers.0/self_attn/Concat_3") for n in g.node))
        for nm in se.PRE_ENCODE_MASK_MULS:
            self.assertNotIn(f"/pre_encode/conv/{nm}", names)
        # the broadcast mask Expands that fed those 8 Muls are dead and pruned (a few pre_encode Where nodes
        # stay alive because they still feed the conv.0 quantized-scale computation; -377 nodes total)
        for exp_nm in ("Expand_5", "Expand_6", "Expand_9", "Expand_10", "Expand_11", "Expand_14", "Expand_15", "Expand_16"):
            self.assertNotIn(f"/pre_encode/conv/{exp_nm}", names)
        self.assertNotIn("/pre_encode/conv/Mul_7_output_0_QuantizeLinear", names)
        # check from serialized bytes after releasing the ModelProto (keeps checker peak memory low)
        b_new = m_new.SerializeToString()
        del m_new, g, names, ex_new
        gc.collect()
        onnx.checker.check_model(b_new)
        del b_new
        gc.collect()
        # mask-capable live graph: default without nomask (self-attention mask Where/Cast kept): 5151 nodes
        m_mc, ex_mc = self._build(("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask"))
        g = m_mc.graph
        names = {n.name for n in g.node}
        self.assertEqual((len(g.node), len(g.input), len(g.output)), (5151, 101, 74))
        self.assertNotIn("nomask", ex_mc["graph_opts"])
        self.assertIn("/layers.0/self_attn/Where", names)                # attention mask path preserved for M8
        self.assertNotIn("/layers.0/self_attn/Reshape_3", names)
        for nm in se.PRE_ENCODE_MASK_MULS:
            self.assertNotIn(f"/pre_encode/conv/{nm}", names)
        b_mc = m_mc.SerializeToString()
        del m_mc, g, names, ex_mc
        gc.collect()
        onnx.checker.check_model(b_mc)
        del b_mc
        gc.collect()

    def test_conv_halo_graph_transform(self):
        import onnx
        m_h, ex_h = self._build(se.DEFAULT_GRAPH_OPTS + ("conv_halo",))
        g = m_h.graph
        names = {n.name for n in g.node}
        in_names = [i.name for i in g.input]
        self.assertEqual((len(g.input), len(g.output)), (102, 74))
        self.assertIn("halo_scale", in_names)
        self.assertEqual(ex_h["graph_opts"], se.DEFAULT_GRAPH_OPTS + ("conv_halo",))
        for k in range(se.NL):
            self.assertNotIn(f"/layers.{k}/conv/depthwise_conv/Pad", names)
            padn = next(n for n in g.node if n.name == f"gopt/halo/pad_concat_{k}")
            self.assertEqual(padn.op_type, "Concat")
            self.assertEqual(list(padn.input), [f"convsub/conv_in_{k}", f"gopt/halo/halo_scaled_{k}"])
            self.assertEqual(padn.output[0], f"/layers.{k}/conv/depthwise_conv/Pad_output_0")
            for nm in (f"gopt/halo/reduce_mean_{k}", f"gopt/halo/concat4_{k}", f"gopt/halo/scale_{k}"):
                self.assertIn(nm, names)
            rm = next(n for n in g.node if n.name == f"gopt/halo/reduce_mean_{k}")
            self.assertEqual(list(rm.input), [f"/layers.{k}/conv/Where_output_0"])
        self.assertEqual(len(g.node), 5007 + 3 * se.NL)
        # the halo graph is a strict superset of the default graph inputs + scalar halo_scale
        b_h = m_h.SerializeToString()
        del m_h, g, names, ex_h
        gc.collect()
        onnx.checker.check_model(b_h)
        del b_h
        gc.collect()


@unittest.skipUnless(MODEL_OK and DATA.exists(), "parakeet06b-v2 model / golden reference not available")
class TestConvHaloModel(unittest.TestCase):
    """Wave-11 conv-halo graph: zero halo is bit-exact U24; halo modes and tail gate feed the right scales."""

    @classmethod
    def setUpClass(cls):
        cls.halo_sess = se.build_encoder_session(
            lookahead_q=16, threads=2, graph_opts=se.DEFAULT_GRAPH_OPTS + ("conv_halo",))
        cls.tdt = se.TDTDecoder(threads=2)
        with np.load(DATA, allow_pickle=False) as z:
            cls.golden = {k: z[k] for k in z.files}

    @classmethod
    def tearDownClass(cls):
        del cls.halo_sess, cls.tdt
        gc.collect()

    def test_conv_halo_runtime_modes(self):
        self.assertEqual(len(self.halo_sess.get_inputs()), 102)
        self.assertEqual(self.halo_sess._frost_graph_opts, se.DEFAULT_GRAPH_OPTS + ("conv_halo",))
        # whole-file single-shot on the halo graph with halo_scale=0.0 is bit-exact with the original encoder
        frames = se.single_shot_encode(self.halo_sess, self.golden["mel_norm"])
        np.testing.assert_array_equal(frames, self.golden["enc_frames"])
        self.assertEqual(float(np.abs(frames - self.golden["enc_frames"]).max()), 0.0)
        text, _ = se.batch_tdt(self.tdt, frames)
        self.assertEqual(text, str(self.golden["text"]))
        # streaming chunks: none=0.0 everywhere, mean=1.0 everywhere, mean_tailgate=1 full / 0 truncated tail
        # (golden audio is 2 s; repeat it 3x -> 6 s = ~76 encoder frames: 2 full-window chunks + tail chunks)
        audio6s = np.ascontiguousarray(np.tile(self.golden["audio"], 3).astype(np.float32))
        mel = se.mel_frontend(audio6s)
        T_exp = (mel.shape[1] + 7) // 8
        res = {}
        for mode in ("none", "mean_tailgate", "mean"):
            enc = se.StatefulParakeetEncoder(
                self.halo_sess, core_q=16, lookahead=24, left_cache=128, cache_window=128, conv_halo=mode)
            chunks = enc.feed_mel(mel) + enc.finish()
            scales = [c.conv_halo_scale for c in chunks]
            if mode == "none":
                self.assertEqual(set(scales), {0.0})
            elif mode == "mean":
                self.assertEqual(set(scales), {1.0})
            else:
                # 6 s golden clip: 3 full-lookahead feed_mel chunks (halo=1) + 2 truncated finish chunks (halo=0)
                self.assertEqual(len(chunks), 5)
                self.assertEqual(scales, [1.0, 1.0, 1.0, 0.0, 0.0])
            res[mode] = np.concatenate([c.frames for c in chunks], axis=0)
        self.assertEqual(res["none"].shape, res["mean"].shape)
        self.assertGreater(float(np.abs(res["none"] - res["mean"]).max()), 1e-4)
        self.assertGreater(float(np.abs(res["none"] - res["mean_tailgate"]).max()), 1e-4)

    def test_rescue_snapshot_restore_and_finish_stepping(self):
        audio6s = np.ascontiguousarray(np.tile(self.golden["audio"], 3).astype(np.float32))
        mel = se.mel_frontend(audio6s)
        def mk():
            return se.StatefulParakeetEncoder(self.halo_sess, core_q=16, lookahead=24, left_cache=128,
                                              cache_window=128, conv_halo="none")
        ref = mk()
        chunks_ref = ref.feed_mel(mel) + ref.finish()
        self.assertGreaterEqual(len(chunks_ref), 2)
        # finish(max_chunks=1) steps tail chunks one at a time, bit-identical to finish()
        e = mk()
        full = e.feed_mel(mel)
        tail = []
        while not e._finished:
            tail += e.finish(max_chunks=1)
        got = full + tail
        self.assertEqual(len(got), len(chunks_ref))
        for a, b in zip(got, chunks_ref):
            self.assertEqual(a.chunk, b.chunk)
            self.assertEqual(a.conv_halo_scale, b.conv_halo_scale)
            np.testing.assert_array_equal(a.frames, b.frames)
        self.assertEqual(getattr(ref, "_finished", True), True)
        # snapshot/restore after chunk 0: replay from the restored state with mean halo from chunk 1 on
        first_block = 8 * (16 + 24)                       # 320 mel frames -> exactly one full-window chunk
        e2 = mk()
        first = e2.feed_mel(mel[:, :first_block])
        self.assertEqual(len(first), 1)
        e2.set_chunk_halo_policy(lambda ci: "mean" if ci >= 1 else None)
        snap = e2.snapshot_state()
        rest1 = e2.feed_mel(mel[:, e2.n_mel:]) + e2.finish()
        self.assertEqual(rest1[0].chunk, 1)
        self.assertEqual(set(c.conv_halo_scale for c in rest1), {1.0})
        e2.restore_state(snap)
        e2.set_chunk_halo_policy(lambda ci: "mean" if ci >= 1 else None)
        rest2 = e2.feed_mel(mel[:, e2.n_mel:]) + e2.finish()
        self.assertEqual(len(rest2), len(rest1))
        for a, b in zip(rest1, rest2):
            self.assertEqual(a.chunk, b.chunk)
            np.testing.assert_array_equal(a.frames, b.frames)
        # restored state with no policy (zero halo) is bit-identical to the baseline chunks 1..end
        e3 = mk()
        e3.feed_mel(mel[:, :first_block])
        rest3 = e3.feed_mel(mel[:, e3.n_mel:]) + e3.finish()
        for a, b in zip(rest3, chunks_ref[1:]):
            self.assertEqual(a.chunk, b.chunk)
            np.testing.assert_array_equal(a.frames, b.frames)
        # IncrementalTDT snapshot/restore: replayed decode emits the same pieces/trace
        frames = np.concatenate([c.frames for c in chunks_ref], axis=0)
        inc = se.IncrementalTDT(self.tdt)
        inc.feed(frames[:24])
        tst = inc.snapshot_state()
        ta = inc.feed(frames[24:])
        pieces_a = list(inc.pieces)
        frames_a = [r["frame"] for r in inc.trace]
        inc.restore_state(tst)
        self.assertEqual(inc.pieces, pieces_a[:len(inc.pieces)])
        tb = inc.feed(frames[24:])
        self.assertEqual(inc.pieces, pieces_a)
        self.assertEqual([r["frame"] for r in inc.trace], frames_a)
        self.assertEqual([x["piece"] for x in ta], [x["piece"] for x in tb])

    def test_session_rewind_rescue_end_to_end(self):
        class _ForcedZ1(se.CollapseDetector):
            """Force a provisional Z1 alert at chunk 1 and confirmation at chunk 2."""
            def update(self, chunk):
                ci, tok = int(chunk.chunk), int(chunk.tokens_emitted)
                if self.alert is None and ci == 1:
                    self.alert = self._make_alert(chunk, "forced_z1", tail_cancel=True, state="provisional")
                    self._awaiting_confirmation = True
                    return self.alert
                if (self._awaiting_confirmation and self.alert is not None
                        and ci > int(self.alert["chunk"]) and bool(chunk.speech_active)):
                    self._awaiting_confirmation = False
                    self.confirmed = True
                    self.alert["state"] = "confirmed"
                    self.alert["confirmed_chunk"] = ci
                self.tokens_total += tok
                if chunk.speech_active:
                    self.speech_sec += float(chunk.core) * se.FRAME_S
                return None
        audio6s = np.ascontiguousarray(np.tile(self.golden["audio"], 3).astype(np.float32))
        enc = se.StatefulParakeetEncoder(self.halo_sess, core_q=16, lookahead=24, left_cache=128,
                                         cache_window=128, conv_halo="none")
        sess = se.StatefulParakeetSession(enc, self.tdt, normalizer="running", rescue="rewind")
        self.assertTrue(sess.rescue_enabled)
        sess.detector = _ForcedZ1()
        res = sess.feed_audio(audio6s)
        fin = sess.finish()
        self.assertTrue(sess.rescued)
        self.assertEqual(sess.rescue_count, 1)
        self.assertEqual(sess.text_source, "streaming")
        self.assertIsNone(sess.collapse_alert)
        self.assertTrue(res.rescued or fin.rescued)
        ev = sess.rescue_events[0]
        self.assertEqual((ev["source"], ev["first_zero"], ev["rewind_to"]), ("z1_confirm", 1, 0))
        ct = [len(c.tokens) for c in sess.chunks]
        self.assertEqual(len(ct), 5)              # 3 full-window + 2 tail chunks for 6 s of audio
        self.assertEqual([c.chunk for c in sess.chunks], list(range(len(ct))))
        self.assertEqual([t.index for t in sess.tokens], list(range(len(sess.tokens))))
        self.assertEqual(set(c.conv_halo_scale for c in sess.chunks), {1.0})
        self.assertIsNone(sess.fallback_elapsed_s)
        self.assertTrue(sess.text)


@unittest.skipUnless(MODEL_OK and DATA.exists() and WAV.exists(),
                     "parakeet06b-v2 model / golden reference / wav not available")
class TestStatefulEncoderModel(_ModelTestBase):
    """Default session: bit-exact optimized graph (``linpos_cache`` + ``dw_exact`` + ``nomask``)."""

    def test_default_graph_opts_session_and_linpos_cache(self):
        self.assertEqual(se.DEFAULT_GRAPH_OPTS,
                         ("linpos_cache", "linpos_pt", "dw_exact", "nomask", "pre_nomask"))
        self.assertEqual(se._normalize_graph_opts(None), ())
        self.assertEqual(se._normalize_graph_opts(False), ())
        self.assertEqual(se._normalize_graph_opts("none"), ())
        self.assertEqual(se._normalize_graph_opts(True), se.DEFAULT_GRAPH_OPTS)
        self.assertEqual(se._normalize_graph_opts("default"), se.DEFAULT_GRAPH_OPTS)
        # canonical order: legacy option subsets normalize to their own canonical tuples
        self.assertEqual(se._normalize_graph_opts("linpos_cache+dw_exact+nomask"),
                         ("linpos_cache", "dw_exact", "nomask"))
        self.assertEqual(se._normalize_graph_opts("pre_nomask+nomask+dw_exact+linpos_pt+linpos_cache"),
                         se.DEFAULT_GRAPH_OPTS)
        self.assertEqual(se._normalize_graph_opts("linpos_pt+linpos_cache+dw_exact+pre_nomask"),
                         ("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask"))
        self.assertEqual(se._normalize_graph_opts(["linpos", "dw"]), ("linpos_cache", "dw_exact"))
        with self.assertRaises(ValueError):
            se._normalize_graph_opts(["nope"])
        with self.assertRaises(ValueError):
            se._normalize_graph_opts("linpos_pt+dw_exact")   # linpos_pt requires linpos_cache
        in_names = [i.name for i in self.enc_sess.get_inputs()]
        out_objs = self.enc_sess.get_outputs()
        out_names = [o.name for o in out_objs]
        self.assertEqual((len(in_names), len(out_names)), (101, 74))
        for k in range(se.NL):
            self.assertIn(f"linear_pos_{k}", in_names)
        lp0 = next(i for i in self.enc_sess.get_inputs() if i.name == "linear_pos_0")
        self.assertEqual(len(lp0.shape), 4)                  # linpos_pt: [1, 8, 128, T_rel]
        self.assertEqual(tuple(lp0.shape[:3]), (1, 8, 128))
        self.assertEqual(self.enc_sess._frost_core_q, 16)
        self.assertEqual(self.enc_sess._frost_graph_opts, se.DEFAULT_GRAPH_OPTS)
        cache = self.enc_sess._frost_linpos_cache
        self.assertIsInstance(cache, se.LinPosCache)
        self.assertTrue(cache.pretranspose)
        # default U24 pin policy = ramp/steady {40, 56, ..., 168} + tail LRU(2)
        self.assertEqual((cache.pin_base, cache.pin_mod, cache.max_tail_entries), (40, 16, 2))

    def test_linpos_cache_t_total_coverage_shapes_and_policy(self):
        cache = self.enc_sess._frost_linpos_cache
        cache.set_pin_policy(40, 16)
        pinned = {40, 56, 72, 88, 104, 120, 136, 152, 168}
        for T in sorted(pinned):
            o = cache.get(T)
            self.assertEqual(len(o), se.NL)
            # linpos_pt: cached tensors are directly the pre-transposed layout [1, 8, 128, 2T-1]
            self.assertEqual(o[0].shape, (1, 8, 128, 2 * T - 1))
            self.assertEqual(o[0].dtype, np.float32)
            self.assertTrue(all(a.dtype == np.float32 and a.flags["C_CONTIGUOUS"] for a in o))
            o2 = cache.get(T)
            self.assertIs(o2, o)                     # cache hit returns the same arrays (no recompute)
            self.assertIn(T, cache.pinned)
        # fresh tail T_total: computed once, then served from the LRU
        t_tail = 149
        before = cache.compute_count.get(t_tail, 0)
        o1 = cache.get(t_tail)
        self.assertEqual(o1[0].shape, (1, 8, 128, 2 * t_tail - 1))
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
                                              "cache_mb", "pin_base", "pin_mod", "max_tail_entries",
                                              "pretranspose"})
        self.assertTrue(cache.stats()["pretranspose"])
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

    def test_relpos_trim_bit_exact_iobinding_plain_and_provisional(self):
        # 16 s clip: reaches the steady U24 geometry T_total=168 (E=40, M=207 vs T_rel=335) for
        # 3 consecutive full-window chunks, so steady trimming and LRU reuse are both exercised.
        audio = _read_wav(WAV, 16 * 16000)
        mel = se.mel_frontend(audio)
        kw = dict(core_q=16, lookahead=24, left_cache=128, cache_window=128)

        # (1) IOBinding path, trim enabled (default on 4-D linpos_pt graphs)
        enc_io = se.StatefulParakeetEncoder(self.enc_sess, use_iobinding=True, **kw)
        self.assertTrue(enc_io.linpos_pretransposed)
        self.assertTrue(enc_io._relpos_trim_enabled)
        self.assertIsInstance(enc_io._relpos_trimmer, se.LinPosTrimmer)
        chunks_io = enc_io.feed_mel(mel) + enc_io.finish()
        io_stats = enc_io.iobinding_stats
        self.assertTrue(io_stats["active"])
        self.assertGreater(io_stats["calls"], 0)
        self.assertEqual(io_stats["fallback"], 0)
        frames_io = np.concatenate([c.frames for c in chunks_io], axis=0)
        ts = enc_io.relpos_trim_stats
        self.assertTrue(ts["enabled"])
        self.assertGreater(ts["trimmed"], 0)
        self.assertGreater(ts["copies"], 0)
        self.assertGreater(ts["hits"], 0)          # steady T_total=168 repeats reuse trimmed copies
        self.assertLessEqual(ts["cache_bytes"], 2 * se.NL * 207 * 8 * 128 * 4)
        self.assertGreaterEqual(sum(1 for c in chunks_io if c.T_total == 168 and c.T_new == 40), 3)

        # (2) IOBinding path, trim disabled -> bit-identical frames and transcript
        enc_off = se.StatefulParakeetEncoder(self.enc_sess, use_iobinding=True, **kw)
        enc_off._relpos_trim_enabled = False
        chunks_off = enc_off.feed_mel(mel) + enc_off.finish()
        frames_off = np.concatenate([c.frames for c in chunks_off], axis=0)
        self.assertEqual([(c.T_total, c.T_new, c.core) for c in chunks_off],
                         [(c.T_total, c.T_new, c.core) for c in chunks_io])
        np.testing.assert_array_equal(frames_io, frames_off)
        self.assertEqual(float(np.abs(frames_io - frames_off).max()), 0.0)
        self.assertFalse(enc_off.relpos_trim_stats["enabled"])
        self.assertEqual(enc_off.relpos_trim_stats["trimmed"], 0)
        text_io, _ = se.batch_tdt(self.tdt, frames_io)
        text_off, _ = se.batch_tdt(self.tdt, frames_off)
        self.assertEqual(text_io, text_off)
        self.assertTrue(text_io)

        # (3) plain session.run path via a spy session: bit-identical frames and exact fed widths
        spy = _SpySession(self.enc_sess)
        enc_plain = se.StatefulParakeetEncoder(spy, use_iobinding=True, **kw)
        chunks_plain = enc_plain.feed_mel(mel) + enc_plain.finish()
        self.assertFalse(enc_plain.iobinding_stats["active"])
        self.assertGreater(enc_plain.iobinding_stats["plain_calls"], 0)
        frames_plain = np.concatenate([c.frames for c in chunks_plain], axis=0)
        np.testing.assert_array_equal(frames_plain, frames_io)
        self.assertEqual(len(spy.calls), len(chunks_plain))
        expected_widths = []
        for ch in chunks_plain:
            T_rel = 2 * ch.T_total - 1
            M = se.needed_relpos_cols(ch.T_total, ch.T_new)
            expected_widths.append(M if (M < T_rel and M / T_rel <= 0.70) else T_rel)
        self.assertEqual([c["linear_pos_last"] for c in spy.calls],
                         [[w] * se.NL for w in expected_widths])
        self.assertTrue(any(w < 2 * c.T_total - 1 for w, c in zip(expected_widths, chunks_plain)))
        steady = [i for i, ch in enumerate(chunks_plain) if ch.T_total == 168 and ch.T_new == 40]
        self.assertGreaterEqual(len(steady), 3)
        self.assertEqual([expected_widths[i] for i in steady], [207] * len(steady))
        self.assertEqual(spy.calls[0]["linear_pos_last"][0], 79)   # first chunk M == T_rel: untouched
        self.assertTrue(all(w == 2 * c.T_total - 1
                            for w, c in zip(expected_widths[:4], chunks_plain[:4])))   # ramp skipped

        # (4) provisional A=8 encoder (same session/trimmer hook, E=24): trimmed tail, bit-exact
        cache = self.enc_sess._frost_linpos_cache
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pkw = dict(core_q=16, lookahead=8, left_cache=128, cache_window=128)
                enc_a8 = se.StatefulParakeetEncoder(self.enc_sess, use_iobinding=True, **pkw)
                enc_a8_off = se.StatefulParakeetEncoder(self.enc_sess, use_iobinding=True, **pkw)
            enc_a8_off._relpos_trim_enabled = False
            mel5 = se.mel_frontend(self.audio5)
            a8_trim = enc_a8.feed_mel(mel5) + enc_a8.finish()
            a8_off = enc_a8_off.feed_mel(mel5) + enc_a8_off.finish()
            frames_a8 = np.concatenate([c.frames for c in a8_trim], axis=0)
            frames_a8_off = np.concatenate([c.frames for c in a8_off], axis=0)
            np.testing.assert_array_equal(frames_a8, frames_a8_off)
            # A=8 full chunks E=24 (T_total 24, 40, 56 -> M/T_rel > 0.70) stay untrimmed; the 5 s tail trims
            self.assertEqual(enc_a8.relpos_trim_stats["untrimmed"], 3 * se.NL)
            self.assertGreater(enc_a8.relpos_trim_stats["trimmed"], 0)
            self.assertGreater(enc_a8.relpos_trim_stats["copies"], 0)
            self.assertEqual(enc_a8_off.relpos_trim_stats["trimmed"], 0)
            self.assertEqual(frames_a8.shape[0], (mel5.shape[1] + 7) // 8)
        finally:
            cache.set_pin_policy(40, 16)           # A=8 encoder changed the shared cache pin policy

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

    def test_provisional_u8_on_nomask_graph_and_m8_rejected(self):
        cfg = se.get_stream_config("U24")

        def _enc():
            return se.StatefulParakeetEncoder(self.enc_sess, core_q=cfg.core_q, lookahead=cfg.lookahead,
                                              left_cache=cfg.left_cache, cache_window=cfg.cache_window)

        # M8 hides lookahead keys -> non-trivial masks -> rejected on the nomask graph with guidance
        with self.assertRaises(ValueError) as cm:
            se.StatefulParakeetSession(_enc(), self.tdt, provisional_enabled=True, provisional_config="M8")
        msg = str(cm.exception).lower()
        self.assertIn("nomask", msg)
        self.assertIn("graph_opts", msg)
        self.assertIn("m8", msg)
        # constructor validation (unknown config, non-bool flag, IncrementalTDT, bad preset geometry/mask)
        with self.assertRaises(ValueError):
            se.StatefulParakeetSession(_enc(), self.tdt, provisional_config="M4")
        with self.assertRaises(TypeError):
            se.StatefulParakeetSession(_enc(), self.tdt, provisional_enabled="yes")
        with self.assertRaises(ValueError):
            se.StatefulParakeetSession(_enc(), se.IncrementalTDT(self.tdt), provisional_enabled=True)
        bad_q = se.StreamConfig("X", core_q=8, lookahead=8, left_cache=128, cache_window=128)
        with self.assertRaises(ValueError):
            se.StatefulParakeetSession(_enc(), self.tdt, provisional_enabled=True, provisional_config=bad_q)
        bad_mask = se.StreamConfig("Y", core_q=16, lookahead=8, left_cache=128, cache_window=128,
                                   mask_mode="sliding")
        with self.assertRaises(ValueError):
            se.StatefulParakeetSession(_enc(), self.tdt, provisional_enabled=True, provisional_config=bad_mask)
        # U8 keeps the attention mask all-False (visible lookahead keys, chunk_full, L>=W) -> works on nomask graph
        audio = self.audio5
        s_base = self._session("U24", "running")
        res_b, fin_b = _run_ticks(s_base, audio)
        ch_b = [c for r in res_b for c in r.chunks] + list(fin_b.chunks)
        tk_b = [t for r in res_b for t in r.tokens] + list(fin_b.tokens)
        sig_base = _committed_signature(ch_b, tk_b, fin_b, s_base)
        sess = self._session("U24", "running", provisional_enabled=True, provisional_config="U8")
        self.assertEqual(sess._provisional_encoder.graph_opts, se.DEFAULT_GRAPH_OPTS)
        self.assertFalse(sess._provisional_encoder.hide_lookahead_keys)
        self.assertIs(sess._provisional_encoder.session, self.enc_sess)
        results, fin = _run_ticks(sess, audio)
        chunks = [c for r in results for c in r.chunks] + list(fin.chunks)
        tokens = [t for r in results for t in r.tokens] + list(fin.tokens)
        pchunks = [c for r in results for c in r.provisional_chunks]
        ptokens = [t for r in results for t in r.provisional_tokens]
        self.assertGreaterEqual(len(pchunks), 2)
        self.assertTrue(all(c.masked_frac == 0.0 for c in pchunks))   # nomask graph is exact for U8
        self.assertTrue(ptokens)
        self.assertEqual(_committed_signature(chunks, tokens, fin, sess), sig_base)
        self.assertFalse(sess.provisional_collapse_flagged)
        self.assertFalse(sess.provisional_aborted)
        self.assertEqual(fin.provisional_chunks, [])
        self.assertEqual(fin.provisional_tokens, [])
        for pc, cc in zip(pchunks, chunks):
            self.assertEqual((pc.chunk, pc.emitted_before, pc.emitted_after, pc.core, pc.pos_core),
                             (cc.chunk, cc.emitted_before, cc.emitted_after, cc.core, cc.pos_core))
        ps = sess.provisional_stats
        self.assertEqual((ps["config"], ps["feed_chunks"], ps["feed_tokens"]), ("U8", len(pchunks), len(ptokens)))

    # -- wave-10: IO binding parity, Z1 session plumbing, final pass ---------------------------
    def test_iobinding_matches_plain_session_run(self):
        audio = self.audio5
        s_io = self._session("U24", "running", use_iobinding=True)
        self.assertTrue(s_io.encoder._io_enabled)
        r_io = s_io.feed_audio(audio)
        f_io = s_io.finish()
        st_io = s_io.encoder.iobinding_stats
        s_pl = self._session("U24", "running", use_iobinding=False)
        self.assertFalse(s_pl.encoder._io_enabled)
        r_pl = s_pl.feed_audio(audio)
        f_pl = s_pl.finish()
        st_pl = s_pl.encoder.iobinding_stats
        ch_io = list(r_io.chunks) + list(f_io.chunks)
        ch_pl = list(r_pl.chunks) + list(f_pl.chunks)
        self.assertEqual([(c.chunk, c.core, c.T_new, c.T_total) for c in ch_io],
                         [(c.chunk, c.core, c.T_new, c.T_total) for c in ch_pl])
        self.assertEqual(len(ch_io), 4)
        for a, b in zip(ch_io, ch_pl):   # includes the partial final tail chunk (E=15, conv_state_next width 3)
            self.assertTrue(np.array_equal(a.frames, b.frames), f"chunk {a.chunk} frames differ")
        self.assertEqual([(t.frame, t.token, t.piece, round(t.t_s, 9)) for t in s_io.tokens],
                         [(t.frame, t.token, t.piece, round(t.t_s, 9)) for t in s_pl.tokens])
        self.assertEqual((s_io.text, s_io.raw), (s_pl.text, s_pl.raw))
        # full-window chunks (E >= Q) run through IOBinding; the partial final tail chunk (E=15 < Q=16) uses
        # the plain session.run path (its conv_state_next_k width is 3 != declared 4 -> ORT IOBinding check)
        n_tail = sum(1 for c in ch_io if c.T_new < 16)
        self.assertEqual(n_tail, 1)
        self.assertEqual(st_io["calls"], len(ch_io) - n_tail)
        self.assertEqual(st_io["fallback"], 0)
        self.assertEqual(st_io["plain_calls"], n_tail)
        self.assertGreaterEqual(st_io["builds"], 2)
        self.assertEqual(st_pl["calls"], 0)
        self.assertEqual(st_pl["plain_calls"], len(ch_pl))
        self.assertLessEqual(len(st_io["keys"]), s_io.encoder.io_max_keys)
        # reset + second utterance: preallocated buffers are reused for repeated shapes (chunk 0 builds once,
        # steady key reuses slots created before reset) and parity/no fallback hold
        s_io.reset()
        r2 = s_io.feed_audio(audio)
        f2 = s_io.finish()
        self.assertEqual(len(list(r2.chunks) + list(f2.chunks)), len(ch_io))
        st2 = s_io.encoder.iobinding_stats
        self.assertEqual(st2["calls"], 2 * (len(ch_io) - n_tail))
        self.assertEqual(st2["fallback"], 0)
        self.assertEqual(st2["plain_calls"], 2 * n_tail)
        self.assertLessEqual(len(st2["keys"]), s_io.encoder.io_max_keys)
        self.assertTrue(np.array_equal(_concat_frames(list(r2.chunks) + list(f2.chunks)), _concat_frames(ch_io)))

    def test_z1_session_cancel_confirm_and_no_false_alarm(self):
        # (a) real Z1 detector on 1 s good audio: no alert at all or provisional alert cancelled at finish;
        # either way not flagged, no fallback, streaming text unchanged.
        short = self.audio5[:16000]
        sess = self._session("U24", "running")
        r = sess.feed_audio(short)
        fin = sess.finish()
        self.assertFalse(sess.collapse_flagged)
        self.assertIsNone(fin.collapse_alert)
        self.assertFalse(fin.replaced_provisional)
        self.assertEqual(fin.text_source, "streaming")
        self.assertFalse(fin.final_pass["refined"])

        # (b) forced provisional Z1 alert on the only chunk, nothing later -> cancelled at finish, no fallback
        class _ForceZ1(se.CollapseDetector):
            def update(self, chunk):
                if self.alert is None and int(chunk.chunk) == 0:
                    self.alert = self._make_alert(chunk, "zero_speech_tail_cancelled",
                                                  tail_cancel=True, state="provisional")
                    self._awaiting_confirmation = True
                    return self.alert
                return super().update(chunk)

        sess = self._session("U24", "running")
        sess.detector = _ForceZ1()
        r = sess.feed_audio(short)          # 1 s audio: the single chunk is decoded inside finish()
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_single:
            fin = sess.finish()
        self.assertEqual(spy_single.call_count, 0)             # blank tail: no fallback
        self.assertTrue(fin.collapse_cancelled)
        self.assertEqual(fin.collapse_cancelled_alert["reason"], "zero_speech_tail_cancelled")
        self.assertIsNone(fin.collapse_alert)
        self.assertFalse(sess.collapse_flagged)
        self.assertFalse(fin.replaced_provisional)
        self.assertEqual(fin.text_source, "streaming")
        self.assertIsNotNone(sess.collapse_cancelled_alert)     # kept for diagnostics; cleared by reset
        sess.reset()
        self.assertIsNone(sess.collapse_cancelled_alert)

        # (c) forced provisional Z1 alert on chunk 0 of 5 s audio: chunk 1 is a later speech-active chunk ->
        # confirmed, kept at finish, fallback runs once (source fallback_whole)
        sess = self._session("U24", "running")
        sess.detector = _ForceZ1()
        r = sess.feed_audio(self.audio5)
        alert = r.collapse_alert
        self.assertIsNotNone(alert)
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_single:
            fin = sess.finish()
        self.assertEqual(spy_single.call_count, 1)
        self.assertFalse(fin.collapse_cancelled)
        self.assertTrue(sess.collapse_flagged)
        self.assertTrue(sess.collapse_confirmed)
        self.assertEqual(fin.collapse_alert["state"], "confirmed")
        self.assertEqual(fin.collapse_alert["reason"], "zero_speech_tail_cancelled")
        self.assertEqual(sess.collapse_cancelled_alert, None)
        self.assertEqual(fin.text_source, "fallback_whole")
        self.assertTrue(fin.replaced_provisional)
        # final semantics unchanged: refined text == whole-file single-shot transcript
        ref_mel = se.mel_frontend(self.audio5)
        ref_frames = se.single_shot_encode(self.enc_sess, ref_mel)
        ref_text, _ = se.batch_tdt(self.tdt, ref_frames)
        self.assertEqual(fin.text, ref_text)
        self.assertEqual(fin.final_pass["reason"], "collapse_fallback")
        self.assertFalse(fin.final_pass["applied"])
        self.assertTrue(fin.final_pass["refined"])

        # (d) legacy Z_K2 provisional detector never alerts on this good 5 s clip
        sess = self._session("U24", "running", provisional_enabled=True, provisional_config="U8")
        self.assertFalse(sess.provisional_detector.config.tail_cancel)
        results, fin = _run_ticks(sess, self.audio5)
        self.assertFalse(sess.provisional_collapse_flagged)
        self.assertFalse(sess.collapse_flagged)

    def test_final_pass_off_auto_always_gates_and_structure_rebuild(self):
        audio5 = self.audio5
        audio18 = _read_wav(WAV, 18 * 16000)
        # session defaults: final_pass off, reference behavior
        s_def = self._session("U24", "running")
        self.assertEqual(s_def.final_pass, "off")
        r = s_def.feed_audio(audio5)
        f = s_def.finish()
        self.assertEqual(f.text_source, "streaming")
        self.assertEqual(f.final_pass["mode"], "off")
        self.assertEqual(f.final_pass["reason"], "off")
        self.assertFalse(f.final_pass["applied"])
        self.assertFalse(f.final_pass["refined"])
        self.assertIsNone(f.fallback_elapsed_s)
        # invalid modes rejected
        for bad in ("auto on", "on", True, 1, "ALWAYS!", ""):
            with self.assertRaises(ValueError):
                self._session("U24", "running", final_pass=bad)
        self.assertEqual(se.normalize_final_pass("ALWAYS"), "always")
        self.assertEqual(se.normalize_final_pass(None), se.DEFAULT_FINAL_PASS)
        self.assertEqual(se.FINAL_PASS_MODES, ("off", "auto", "always", "smart", "digit"))
        self.assertEqual(se.FINAL_PASS_AUTO_MIN_DUR_S, 6.0)
        # reference streaming transcript (5 s, off) and whole-file reference transcripts
        stream5 = s_def.text
        whole5_mel = se.mel_frontend(audio5)
        whole5_frames = se.single_shot_encode(self.enc_sess, whole5_mel)
        whole5_text, _j, whole5_trace = se.batch_tdt(self.tdt, whole5_frames, return_trace=True)
        whole5_raw = "".join(t["piece"] for t in whole5_trace)
        # forced-auto on a SHORT clip (< 6 s) without collapse flagging: no refinement
        s_auto_short = self._session("U24", "running", final_pass="auto", structure_enabled=True)
        s_auto_short.feed_audio(audio5)
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s:
            fa = s_auto_short.finish()
        self.assertEqual(spy_s.call_count, 0)
        self.assertEqual(fa.text_source, "streaming")
        self.assertEqual((fa.final_pass["mode"], fa.final_pass["reason"], fa.final_pass["applied"],
                          fa.final_pass["refined"], fa.final_pass["pending"]),
                         ("auto", "auto_skip", False, False, False))
        self.assertFalse(fa.replaced_provisional)
        self.assertEqual(fa.text, stream5)
        self.assertTrue(s_auto_short.structure_blocks)
        self.assertTrue(se.validate_structure(stream5, s_auto_short.structure_blocks)["ok"])
        self.assertEqual(fa.structured_blocks, s_auto_short.structure_blocks)
        # forced-auto on a LONG clip (18 s >= 6 s): whole-file refinement runs once at finish.
        # (Utterance-normalized streaming: no real Z1 alert/fallback on this clip; causal running norm has an
        # isolated blank mid-chunk at ~6.4 s that Z1 confirms, which is a collapse fallback, not auto_duration.)
        s_ref18 = self._session("U24", "utterance")
        r_ref = s_ref18.feed_audio(audio18)
        f_ref = s_ref18.finish()
        stream18 = s_ref18.text
        self.assertEqual(f_ref.text_source, "streaming")
        self.assertFalse(s_ref18.collapse_flagged)
        s_auto_long = self._session("U24", "utterance", final_pass="auto", structure_enabled=True)
        ra = s_auto_long.feed_audio(audio18)
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s, \
                mock.patch.object(se, "batch_tdt", wraps=se.batch_tdt) as spy_b:
            fl = s_auto_long.finish()
        self.assertEqual((spy_s.call_count, spy_b.call_count), (1, 1))
        self.assertEqual(fl.text_source, "final_pass_whole")
        self.assertEqual(s_auto_long.text_source, "final_pass_whole")
        fp = fl.final_pass
        self.assertEqual((fp["mode"], fp["reason"], fp["applied"], fp["refined"], fp["pending"], fp["source"]),
                         ("auto", "auto_duration", True, True, False, "final_pass_whole"))
        self.assertEqual(fp["dur_s"], 18.0)
        self.assertEqual(fp["auto_min_dur_s"], 6.0)
        self.assertGreater(fp["elapsed_s"], 0.0)
        self.assertEqual(fp["changed"], bool(s_auto_long.raw != s_ref18.stream_raw))
        # refined text == whole-file single-shot encode + batch TDT on utterance-normalized mel
        ref18_frames = se.single_shot_encode(self.enc_sess, se.mel_frontend(audio18))
        ref18_text, _j2, ref18_trace = se.batch_tdt(self.tdt, ref18_frames, return_trace=True)
        self.assertEqual(s_auto_long.text, ref18_text)
        self.assertEqual(s_auto_long.raw, "".join(t["piece"] for t in ref18_trace))
        # stream view preserved (provisional_text / stream_text / stream_raw), replay frames identical
        self.assertEqual(s_auto_long.provisional_text, stream18)
        self.assertEqual(s_auto_long.stream_text, stream18)
        self.assertEqual(s_auto_long.stream_raw, s_ref18.stream_raw)
        ch_a = list(ra.chunks) + list(fl.chunks)
        ch_r = list(r_ref.chunks) + list(f_ref.chunks)
        self.assertEqual([(c.chunk, c.T_new, len(c.tokens)) for c in ch_a], [(c.chunk, c.T_new, len(c.tokens)) for c in ch_r])
        self.assertEqual([(t.frame, t.token) for t in s_auto_long.tokens], [(t.frame, t.token) for t in s_ref18.tokens])
        self.assertEqual(fl.provisional_text, stream18)
        # structured view + exports rebuilt from the refined transcript tokens (timed) and finalized
        self.assertTrue(s_auto_long.structure_blocks)
        self.assertEqual(s_auto_long.structure_blocks, se.structure_from_tokens(ref18_trace))
        self.assertIn("start_s", s_auto_long.structure_blocks[0]["items"][0])
        self.assertEqual(fl.structured_blocks, s_auto_long.structure_blocks)
        self.assertEqual(fl.structured_markdown, s_auto_long.structure_markdown)
        self.assertEqual(s_auto_long.structure_tail_raw, "")
        self.assertTrue(se.validate_structure(ref18_text, s_auto_long.structure_blocks)["ok"])
        ex = s_auto_long.structure_exports()
        self.assertEqual(set(ex), {"txt", "md", "srt", "vtt", "json"})
        self.assertEqual(" ".join(ex["txt"].split()), ref18_text)
        self.assertEqual(ex["md"], se.blocks_to_markdown(s_auto_long.structure_blocks))
        self.assertIn("-->", ex["srt"])                      # refined timings keep SRT/VTT populated
        self.assertTrue(ex["vtt"].startswith("WEBVTT"))
        self.assertIn("-->", ex["vtt"])
        # finish idempotent: no second refinement
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s2:
            fl2 = s_auto_long.finish()
        self.assertEqual(spy_s2.call_count, 0)
        self.assertEqual(fl2.text, ref18_text)
        self.assertEqual(fl2.text_source, "final_pass_whole")
        self.assertEqual(fl2.final_pass["elapsed_s"], fp["elapsed_s"])
        # Off vs Auto vs Always on the SHORT clip
        s_off = self._session("U24", "running", final_pass="off")
        s_off.feed_audio(audio5)
        fo = s_off.finish()
        self.assertEqual((fo.text, fo.text_source, fo.final_pass["applied"]), (stream5, "streaming", False))
        s_always = self._session("U24", "running", final_pass="always", structure_enabled=True)
        s_always.feed_audio(audio5)
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s3:
            fw = s_always.finish()
        self.assertEqual(spy_s3.call_count, 1)
        self.assertEqual(fw.text_source, "final_pass_whole")
        self.assertEqual((fw.final_pass["mode"], fw.final_pass["reason"], fw.final_pass["applied"],
                          fw.final_pass["refined"]), ("always", "always", True, True))
        self.assertEqual(fw.text, whole5_text)
        self.assertEqual(s_always.raw, whole5_raw)
        self.assertEqual(fw.provisional_text, stream5)
        self.assertEqual(fw.replaced_provisional, bool(whole5_text != stream5 or whole5_raw != s_def.stream_raw))
        self.assertEqual(fw.final_pass["changed"], fw.replaced_provisional)
        self.assertEqual(s_always.structure_blocks, se.structure_from_tokens(whole5_trace))
        self.assertEqual(" ".join(s_always.structure_exports()["txt"].split()), whole5_text)
        self.assertIn("-->", s_always.structure_exports()["srt"])
        # reset clears final-pass state; session can stream again
        s_always.reset()
        self.assertIsNone(s_always.final_pass_stats)
        self.assertFalse(s_always.final_pass_applied)
        self.assertEqual(s_always.text_source, "streaming")
        self.assertEqual(s_always.text, "")
        # feed_mel mode has no buffered audio -> final pass never runs (always -> no_audio)
        s_mel = self._session("U24", "running", final_pass="always")
        mel5 = se.mel_frontend(audio5)
        s_mel.feed_mel(mel5)
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s4:
            fm = s_mel.finish()
        self.assertEqual(spy_s4.call_count, 0)
        self.assertEqual(fm.text_source, "streaming")
        self.assertEqual((fm.final_pass["reason"], fm.final_pass["applied"], fm.final_pass["refined"]),
                         ("no_audio", False, False))

    def test_final_pass_never_double_refines_collapse_fallback(self):
        audio = self.audio5
        stream_sess = self._session("U24", "running")
        stream_sess.feed_audio(audio)
        stream_sess.finish()
        stream_text = stream_sess.text
        ref_mel = se.mel_frontend(audio)
        ref_text, _jn, ref_trace = se.batch_tdt(self.tdt, se.single_shot_encode(self.enc_sess, ref_mel), return_trace=True)

        class _ForceFlag(se.CollapseDetector):
            def update(self, chunk):
                if self.alert is None:
                    self.alert = {"chunk": int(chunk.chunk), "audio_end_s": round(chunk.core_end_s, 4),
                                  "reason": "forced_test", "tokens_cumulative": 0, "speech_sec": 0.0}
                    return self.alert
                return None

        for mode in ("off", "auto", "always"):
            sess = self._session("U24", "running", final_pass=mode, structure_enabled=True)
            sess.detector = _ForceFlag()
            sess.feed_audio(audio)
            with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s, \
                    mock.patch.object(se, "batch_tdt", wraps=se.batch_tdt) as spy_b:
                fin = sess.finish()
            self.assertEqual((spy_s.call_count, spy_b.call_count), (1, 1), mode)
            self.assertEqual(fin.text_source, "fallback_whole", mode)
            self.assertEqual(fin.final_pass["reason"], "collapse_fallback", mode)
            self.assertEqual((fin.final_pass["applied"], fin.final_pass["refined"]), (False, True), mode)
            self.assertEqual(fin.text, ref_text, mode)
            self.assertEqual(sess.raw, "".join(t["piece"] for t in ref_trace), mode)
            self.assertTrue(fin.replaced_provisional, mode)
            self.assertEqual(fin.provisional_text, stream_text, mode)
            self.assertTrue(sess.structure_blocks, mode)
            self.assertEqual(sess.structure_blocks, se.structure_from_tokens(ref_trace), mode)
            self.assertIn("-->", sess.structure_exports()["srt"], mode)

    def test_final_pass_deferred_streaming_final_then_refinement(self):
        audio = self.audio5
        sess = self._session("U24", "running", final_pass="always", structure_enabled=True)
        r = sess.feed_audio(audio)
        with mock.patch.object(se, "single_shot_encode", wraps=se.single_shot_encode) as spy_s:
            fin = sess.finish(defer_refinement=True)
            self.assertEqual(spy_s.call_count, 0)                # streaming final is immediate: no refinement yet
            self.assertTrue(sess.finished)
            self.assertTrue(sess.refinement_pending)
            self.assertEqual(sess.pending_refinement_reason, "always")
            stream_text = fin.text
            self.assertTrue(stream_text)
            self.assertEqual(fin.text_source, "streaming")
            self.assertEqual(fin.text, stream_text)
            self.assertEqual(fin.final_pass["mode"], "always")
            self.assertTrue(fin.final_pass["pending"])
            self.assertFalse(fin.final_pass["refined"])
            self.assertTrue(fin.structured_blocks)
            self.assertTrue(se.validate_structure(stream_text, fin.structured_blocks)["ok"])
            self.assertEqual(fin.structured_blocks, sess.structure_blocks)
            self.assertIsNone(fin.provisional_text)
            self.assertIsNone(fin.fallback_elapsed_s)
            # apply: refinement runs once, text/source/structure/exports update
            self.assertTrue(sess.apply_pending_refinement())
            self.assertEqual(spy_s.call_count, 1)
            self.assertFalse(sess.refinement_pending)
            self.assertFalse(sess.apply_pending_refinement())   # idempotent
            self.assertEqual(spy_s.call_count, 1)
        ref_text, _j, ref_trace = se.batch_tdt(
            self.tdt, se.single_shot_encode(self.enc_sess, se.mel_frontend(audio)), return_trace=True)
        self.assertEqual(sess.text_source, "final_pass_whole")
        self.assertEqual(sess.text, ref_text)
        self.assertEqual(sess.raw, "".join(t["piece"] for t in ref_trace))
        self.assertEqual(sess.provisional_text, stream_text)
        fp = sess.final_pass_stats
        self.assertEqual((fp["mode"], fp["reason"], fp["applied"], fp["refined"], fp["pending"]),
                         ("always", "always", True, True, False))
        self.assertEqual(sess.structure_blocks, se.structure_from_tokens(ref_trace))
        self.assertEqual(" ".join(sess.structure_exports()["txt"].split()), ref_text)
        self.assertIn("-->", sess.structure_exports()["srt"])
        # finish() again returns the refined result without re-running
        fin2 = sess.finish()
        self.assertEqual(fin2.text_source, "final_pass_whole")
        self.assertEqual(fin2.text, ref_text)
        self.assertEqual(fin2.final_pass["elapsed_s"], fp["elapsed_s"])
        self.assertEqual(len(r.chunks) + len(fin.chunks), len(list(r.chunks) + list(fin.chunks)))
        # defer with final_pass=off / short auto: nothing pending, apply_pending_refinement() is a no-op
        for mode in ("off", "auto"):
            s2 = self._session("U24", "running", final_pass=mode)
            s2.feed_audio(audio)
            f2 = s2.finish(defer_refinement=True)
            self.assertFalse(s2.refinement_pending)
            self.assertFalse(s2.apply_pending_refinement())
            self.assertEqual(f2.text_source, "streaming")
            self.assertFalse(f2.final_pass["pending"])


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
        # 3-D linear_pos_cache layout (no linpos_pt): the wave-12 rel-pos trimmer must stay disabled
        self.assertFalse(enc_hidden.linpos_pretransposed)
        self.assertFalse(enc_hidden._relpos_trim_enabled)
        self.assertIsNone(enc_hidden._relpos_trimmer)
        self.assertFalse(enc_hidden.relpos_trim_stats["enabled"])
        enc_slide = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128,
                                               cache_window=128, mask_mode="sliding")
        self.assertEqual(enc_slide.mask_mode, "sliding")
        enc_unb = se.StatefulParakeetEncoder(self.enc_sess, core_q=16, lookahead=24, left_cache=128, cache_window=None)
        self.assertIsNone(enc_unb.cache_window)
        self.assertIsNone(enc_unb._relpos_trimmer)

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

    # -- display-only provisional stream + structural view (mask-capable graph) ------------
    def _baseline_ticks(self, audio, **kw):
        sess = self._session("U24", "running", **kw)
        results, fin = _run_ticks(sess, audio)
        chunks = [c for r in results for c in r.chunks] + list(fin.chunks)
        tokens = [t for r in results for t in r.tokens] + list(fin.tokens)
        pchunks = [c for r in results for c in r.provisional_chunks]
        ptokens = [t for r in results for t in r.provisional_tokens]
        return sess, results, fin, chunks, tokens, pchunks, ptokens

    def test_provisional_m8_u8_preserve_committed_and_reconcile(self):
        audio = self.audio5   # 5 s: provisional feed chunks at ~2.0/3.3/4.6 s, committed at ~3.3/4.6 s
        s_base, res_b, fin_b, ch_b, tk_b, _, _ = self._baseline_ticks(audio)
        sig_base = _committed_signature(ch_b, tk_b, fin_b, s_base)
        self.assertEqual(len(ch_b), 4)   # 63 frames -> 16+16+16+15
        self.assertGreaterEqual(sum(1 for r in res_b if r.chunks), 1)   # committed feed chunk 0 fired before finish
        # structure disabled by default: zero overhead, empty structured fields, no view
        self.assertEqual(s_base.structure_blocks, [])
        self.assertIsNone(s_base.structured)
        self.assertIsNone(s_base.structure_exports())
        self.assertTrue(all(r.structured_blocks == [] and r.structured_markdown == "" and
                            r.structured_tail_raw == "" and r.structured_version == 0 for r in res_b))
        # provisional disabled by default: legacy fields/properties unchanged
        self.assertIsNone(s_base.provisional_config)
        self.assertFalse(s_base.provisional_active)
        self.assertEqual(s_base.provisional_chunks, [])
        self.assertEqual(s_base.provisional_tokens, [])
        self.assertEqual(s_base.provisional_stream_text, "")
        self.assertFalse(s_base.provisional_collapse_flagged)
        self.assertFalse(s_base.provisional_aborted)
        self.assertIsNone(s_base.provisional_stats)
        self.assertTrue(all(r.provisional_chunks == [] and r.provisional_tokens == [] and
                            r.provisional_alert is None for r in res_b))

        for cfg_name in ("M8", "U8"):
            hook: list = []
            sess = self._session("U24", "running", provisional_enabled=True, provisional_config=cfg_name,
                                 on_provisional_chunk=hook.append, structure_enabled=True)
            self.assertEqual(sess.provisional_config.name, cfg_name)
            self.assertTrue(sess.provisional_config.experimental)
            self.assertEqual((sess.provisional_config.core_q, sess.provisional_config.lookahead), (16, 8))
            self.assertIs(sess._provisional_encoder.session, self.enc_sess)   # shared ORT encoder session
            self.assertFalse(sess.provisional_active)                         # not in audio mode yet
            results, fin = _run_ticks(sess, audio)
            chunks = [c for r in results for c in r.chunks] + list(fin.chunks)
            tokens = [t for r in results for t in r.tokens] + list(fin.tokens)
            pchunks = [c for r in results for c in r.provisional_chunks]
            ptokens = [t for r in results for t in r.provisional_tokens]
            # 1) committed stream identical to baseline (chunk grid, tokens, final text/raw)
            self.assertEqual(_committed_signature(chunks, tokens, fin, sess), sig_base, cfg_name)
            # 2) first dim text lands >= 0.9 s (tick grid) earlier than the first committed chunk
            first_commit_tick = next(i for i, r in enumerate(results) if r.chunks)
            first_prov_tick = next(i for i, r in enumerate(results) if r.provisional_chunks)
            self.assertGreaterEqual(first_commit_tick - first_prov_tick, 9, cfg_name)
            self.assertLess(results[first_prov_tick].provisional_chunks[0].audio_ready_s,
                            results[first_commit_tick].chunks[0].audio_ready_s - 1.0, cfg_name)
            # 3) provisional chunks share the committed Q=16 chunk grid (frame-for-frame)
            self.assertGreaterEqual(len(pchunks), 2, cfg_name)
            feed_committed = [c for r in results for c in r.chunks]
            self.assertLessEqual(len(pchunks), len(chunks), cfg_name)
            cum = 0
            for idx, pc in enumerate(pchunks):
                cc = chunks[idx]   # same Q=16 chunk grid as committed, including the committed tail chunk
                self.assertEqual((pc.chunk, pc.emitted_before, pc.emitted_after, pc.core, pc.pos_core),
                                 (cc.chunk, cc.emitted_before, cc.emitted_after, cc.core, cc.pos_core), cfg_name)
                self.assertEqual(pc.emitted_before, 16 * idx, cfg_name)
                self.assertEqual(pc.T_new, pc.core + 8, cfg_name)   # A=8 lookahead
                self.assertEqual(pc.frames.shape, (pc.core, 1024))
                self.assertIsNotNone(pc.raw_mel_max)
                self.assertEqual(pc.speech_active, pc.raw_mel_max > se.GATE_RAW_MEL_MAX)
                self.assertEqual(set(pc.joiner), {"n_joins", "n_blank_joins", "frames_advanced"})
                cum += len(pc.tokens)
                self.assertEqual(pc.tokens_cumulative, cum)
                for t in pc.tokens:
                    self.assertTrue(pc.emitted_before <= t.frame < pc.emitted_after, (cfg_name, t.frame))
                    self.assertEqual(t.chunk, pc.chunk)
                    self.assertAlmostEqual(t.t_s, (t.frame + 1) * 0.08, places=12)
                    self.assertAlmostEqual(t.lag_s, pc.audio_ready_s - t.t_s, places=12)
            # M8 hides lookahead keys of full-window chunks (non-trivial masks); U8 keeps mask all-False
            if cfg_name == "M8":
                self.assertGreater(pchunks[0].masked_frac, 0.0)
            else:
                self.assertEqual(pchunks[0].masked_frac, 0.0)
            # 4) provisional tokens: append-only, sequential indices, nondecreasing frames
            self.assertEqual([t.index for t in ptokens], list(range(len(ptokens))))
            self.assertEqual([t.frame for t in ptokens], sorted(t.frame for t in ptokens))
            self.assertEqual([(t.frame, t.piece) for c in pchunks for t in c.tokens],
                             [(t.frame, t.piece) for t in ptokens])
            self.assertTrue(ptokens, cfg_name)
            self.assertEqual(len(sess.provisional_chunks), len(pchunks))
            self.assertTrue(all(a is b for a, b in zip(sess.provisional_chunks, pchunks)))
            self.assertEqual(sess.provisional_tokens, ptokens)
            self.assertEqual(len(hook), len(pchunks))
            self.assertTrue(all(a is b for a, b in zip(hook, pchunks)))
            self.assertEqual(sess.provisional_stream_text,
                             "".join(t.piece for t in ptokens).replace("\u2581", " ").strip())
            self.assertTrue(sess.provisional_stream_text)
            self.assertFalse(sess.provisional_collapse_flagged)
            self.assertIsNone(sess.provisional_collapse_alert)
            self.assertFalse(sess.provisional_aborted)
            self.assertIsNone(sess.provisional_abort_reason)
            # 5) finish() never flushes the provisional stream; no provisional chunks returned by finish
            self.assertEqual(fin.provisional_chunks, [])
            self.assertEqual(fin.provisional_tokens, [])
            self.assertIsNone(fin.provisional_alert)
            self.assertFalse(sess.provisional_active)
            self.assertEqual(sess._provisional_encoder.cache_len, pchunks[-1].emitted_after)
            self.assertEqual(sess.encoder.cache_len, chunks[-1].emitted_after)
            ps = sess.provisional_stats
            self.assertEqual((ps["config"], ps["feed_chunks"], ps["feed_tokens"], ps["flagged"], ps["aborted"],
                              ps["abort_reason"]), (cfg_name, len(pchunks), len(ptokens), False, False, None))
            self.assertEqual(ps["chunk_n_tokens"], [len(c.tokens) for c in pchunks])
            self.assertGreater(ps["enc_s"], 0.0)
            self.assertIsNotNone(ps["enc_rtf"])
            self.assertFalse(sess.collapse_flagged)
            self.assertEqual(sess.text_source, "streaming")
            # 6) structural view over committed tokens: finalize == static structure of raw text
            raw_text = sess.raw.replace("\u2581", " ").strip()
            self.assertEqual(raw_text, sess.text)
            sblocks = sess.structure_blocks
            self.assertTrue(sblocks)
            self.assertEqual(fin.structured_blocks, sblocks)
            self.assertEqual(fin.structured_markdown, sess.structure_markdown)
            self.assertEqual(fin.structured_tail_raw, "")
            self.assertEqual(fin.structured_version, sess.structure_version)
            self.assertEqual(sess.structure_tail_raw, "")
            self.assertEqual(sess.structure_markdown, se.blocks_to_markdown(sblocks))
            self.assertEqual(sblocks, se.structure_from_tokens(tokens))
            v = se.validate_structure(raw_text, sblocks)
            self.assertTrue(v["ok"], v["errors"])
            ex = sess.structure_exports()
            self.assertEqual(set(ex), {"txt", "md", "srt", "vtt", "json"})
            self.assertEqual(ex["md"], sess.structure_markdown)
            self.assertEqual(" ".join(ex["txt"].split()), sess.text)
            structured_steps = [r for r in results if r.chunks]
            self.assertTrue(structured_steps)
            self.assertTrue(all(r.structured_version >= 1 for r in structured_steps))
            self.assertTrue(se.is_stable_prefix(structured_steps[-1].structured_blocks, sblocks))
            # 7) reset clears provisional + structure state; rerun deterministic
            sess.reset()
            self.assertEqual(sess.provisional_chunks, [])
            self.assertEqual(sess.provisional_tokens, [])
            self.assertEqual(sess.provisional_stream_text, "")
            self.assertFalse(sess.provisional_collapse_flagged)
            self.assertFalse(sess.provisional_aborted)
            self.assertEqual(sess._provisional_encoder.cache_len, 0)
            self.assertEqual(sess.structure_blocks, [])
            self.assertEqual(sess.structure_version, 0)
            self.assertEqual(sess.structure_tail_raw, "")
            hook.clear()
            results2, fin2 = _run_ticks(sess, audio)
            pchunks2 = [c for r in results2 for c in r.provisional_chunks]
            ptokens2 = [t for r in results2 for t in r.provisional_tokens]
            chunks2 = [c for r in results2 for c in r.chunks] + list(fin2.chunks)
            tokens2 = [t for r in results2 for t in r.tokens] + list(fin2.tokens)
            self.assertEqual([(t.frame, t.piece, t.t_s) for t in ptokens2],
                             [(t.frame, t.piece, t.t_s) for t in ptokens])
            self.assertEqual([(c.chunk, c.emitted_before, c.emitted_after) for c in pchunks2],
                             [(c.chunk, c.emitted_before, c.emitted_after) for c in pchunks])
            self.assertEqual(len(hook), len(pchunks2))
            self.assertEqual(_committed_signature(chunks2, tokens2, fin2, sess), sig_base)
            self.assertEqual(sess.structure_blocks, sblocks)

    def test_provisional_collapse_alert_clears_and_aborts(self):
        audio = self.audio5
        s_base, res_b, fin_b, ch_b, tk_b, _, _ = self._baseline_ticks(audio)
        sig_base = _committed_signature(ch_b, tk_b, fin_b, s_base)

        class _FlagOnChunk(se.CollapseDetector):
            def __init__(self, target):
                super().__init__(se.DetectorConfig(tail_cancel=False))   # legacy Z_K2 alert shape (5 keys)
                self.target = int(target)

            def update(self, chunk):
                alert = super().update(chunk)
                if alert is None and self.alert is None and int(chunk.chunk) == self.target:
                    self.alert = self._make_alert(chunk, "zero_run_2")
                    return self.alert
                return alert

        hook: list = []
        sess = self._session("U24", "running", provisional_enabled=True, provisional_config="M8",
                             on_provisional_chunk=hook.append)
        sess.provisional_detector = _FlagOnChunk(1)   # alert on provisional chunk 1 (audio ~3.3 s)
        results, fin = _run_ticks(sess, audio)
        chunks = [c for r in results for c in r.chunks] + list(fin.chunks)
        tokens = [t for r in results for t in r.tokens] + list(fin.tokens)
        pchunks = [c for r in results for c in r.provisional_chunks]
        ptokens = [t for r in results for t in r.provisional_tokens]
        alerts = [(i, r.provisional_alert) for i, r in enumerate(results) if r.provisional_alert is not None]
        self.assertEqual(len(alerts), 1)
        alert_step, alert = alerts[0]
        self.assertEqual((alert["chunk"], alert["reason"]), (1, "zero_run_2"))
        self.assertEqual(alert["tokens_cumulative"], len(ptokens))
        self.assertEqual(set(alert), {"chunk", "audio_end_s", "reason", "tokens_cumulative", "speech_sec"})
        # alert fires on provisional chunk 1; its chunk/tokens are returned, nothing decoded afterwards
        self.assertEqual([c.chunk for c in pchunks], [0, 1])
        self.assertEqual(len(hook), 2)
        self.assertTrue(sess.provisional_collapse_flagged)
        self.assertEqual(sess.provisional_collapse_alert, alert)
        self.assertTrue(sess.provisional_aborted)
        self.assertEqual(sess.provisional_abort_reason, "zero_run_2")
        self.assertFalse(sess.provisional_active)
        self.assertTrue(all(not r.provisional_chunks and not r.provisional_tokens and r.provisional_alert is None
                            for r in results[alert_step + 1:]))
        self.assertEqual(sess._provisional_encoder.cache_len, 32)   # = pchunks[-1].emitted_after; chunk 2 never ran
        self.assertEqual(sess._provisional_encoder.cache_len, pchunks[-1].emitted_after)
        self.assertEqual(len(ptokens), sum(len(c.tokens) for c in pchunks))
        self.assertEqual(fin.provisional_chunks, [])
        self.assertEqual(fin.provisional_tokens, [])
        self.assertIsNone(fin.provisional_alert)
        ps = sess.provisional_stats
        self.assertEqual((ps["config"], ps["feed_chunks"], ps["feed_tokens"], ps["flagged"], ps["aborted"],
                          ps["abort_reason"]), ("M8", 2, len(ptokens), True, True, "zero_run_2"))
        self.assertEqual(ps["alert"], alert)
        # committed stream completely unaffected by the provisional alert
        self.assertEqual(_committed_signature(chunks, tokens, fin, sess), sig_base)
        self.assertFalse(sess.collapse_flagged)
        self.assertEqual(sess.text_source, "streaming")

    def test_provisional_inert_for_utterance_norm_and_feed_mel(self):
        audio = self.audio5
        # (a) utterance normalizer (non-causal): provisional is inert, committed parity preserved
        s_utt = self._session("U24", "utterance", provisional_enabled=True, provisional_config="M8")
        res_u, fin_u = _run_ticks(s_utt, audio)
        self.assertFalse(s_utt.provisional_active)
        self.assertTrue(all(not r.provisional_chunks and not r.provisional_tokens and r.provisional_alert is None
                            for r in res_u))
        self.assertEqual(s_utt.provisional_chunks, [])
        self.assertEqual(s_utt.provisional_tokens, [])
        self.assertEqual(s_utt.provisional_stream_text, "")
        self.assertEqual(s_utt._provisional_encoder.cache_len, 0)
        ps = s_utt.provisional_stats
        self.assertEqual((ps["feed_chunks"], ps["feed_tokens"], ps["flagged"], ps["aborted"]), (0, 0, False, False))
        ref = self._session("U24", "utterance")
        ref_u, ref_fin = _run_ticks(ref, audio)
        chunks_ref = [c for r in ref_u for c in r.chunks] + list(ref_fin.chunks)
        chunks_u = [c for r in res_u for c in r.chunks] + list(fin_u.chunks)
        self.assertEqual(fin_u.text, ref_fin.text)
        self.assertEqual([(c.emitted_before, c.emitted_after, c.core, c.T_new) for c in chunks_u],
                         [(c.emitted_before, c.emitted_after, c.core, c.T_new) for c in chunks_ref])
        # (b) feed_mel mode: provisional is inert too (audio mode only)
        s_mel = self._session("U24", "running", provisional_enabled=True, provisional_config="M8")
        r = s_mel.feed_mel(se.mel_frontend(audio))
        self.assertFalse(s_mel.provisional_active)
        self.assertEqual(r.provisional_chunks, [])
        self.assertEqual(r.provisional_tokens, [])
        fin_m = s_mel.finish()
        self.assertEqual(s_mel.provisional_chunks, [])
        self.assertEqual(s_mel._provisional_encoder.cache_len, 0)
        self.assertEqual(fin_m.provisional_chunks, [])

    def test_committed_collapse_aborts_provisional_and_fallback_rebuilds_structure(self):
        audio = self.audio5

        class _ForceFlag(se.CollapseDetector):
            def update(self, chunk):
                if self.alert is None:
                    self.alert = {"chunk": int(chunk.chunk), "audio_end_s": round(chunk.core_end_s, 4),
                                  "reason": "forced_test", "tokens_cumulative": 0, "speech_sec": 0.0}
                    return self.alert
                return None

        # reference: committed stream with the same forced detector, no provisional
        s_ref = self._session("U24", "running")
        s_ref.detector = _ForceFlag()
        res_ref, fin_ref = _run_ticks(s_ref, audio)
        ch_ref = [c for r in res_ref for c in r.chunks] + list(fin_ref.chunks)
        tk_ref = [t for r in res_ref for t in r.tokens] + list(fin_ref.tokens)
        sig_ref = _committed_signature(ch_ref, tk_ref, fin_ref, s_ref)
        self.assertTrue(fin_ref.replaced_provisional)

        hook: list = []
        sess = self._session("U24", "running", provisional_enabled=True, provisional_config="M8",
                             on_provisional_chunk=hook.append, structure_enabled=True)
        sess.detector = _ForceFlag()
        results, fin = _run_ticks(sess, audio)
        chunks = [c for r in results for c in r.chunks] + list(fin.chunks)
        tokens = [t for r in results for t in r.tokens] + list(fin.tokens)
        pchunks = [c for r in results for c in r.provisional_chunks]
        # provisional chunk 0 fired at ~2.0 s, before committed chunk 0 (~3.3 s) triggered the alert
        self.assertEqual([c.chunk for c in pchunks], [0])
        alert_step = next(i for i, r in enumerate(results) if r.collapse_alert is not None)
        self.assertGreater(alert_step, next(i for i, r in enumerate(results) if r.provisional_chunks))
        self.assertTrue(sess.provisional_aborted)
        self.assertEqual(sess.provisional_abort_reason, "committed_collapse")
        self.assertFalse(sess.provisional_collapse_flagged)   # provisional detector itself never fired
        self.assertTrue(all(not r.provisional_chunks and not r.provisional_tokens for r in results[alert_step:]))
        self.assertEqual(sess._provisional_encoder.cache_len, 16)   # never advanced past provisional chunk 0
        self.assertFalse(sess.provisional_active)
        # committed + fallback identical to the no-provisional reference
        self.assertEqual(_committed_signature(chunks, tokens, fin, sess), sig_ref)
        self.assertEqual(fin.text_source, "fallback_whole")
        self.assertTrue(fin.replaced_provisional)
        ps = sess.provisional_stats
        self.assertEqual((ps["feed_chunks"], ps["aborted"], ps["abort_reason"], ps["flagged"]),
                         (1, True, "committed_collapse", False))
        # structural view rebuilt from the fallback transcript (replacement, not append) and finalized
        fb_text = fin.text
        sblocks = sess.structure_blocks
        self.assertEqual(fin.structured_blocks, sblocks)
        self.assertEqual(sess.structure_tail_raw, "")
        self.assertEqual(fin.structured_tail_raw, "")
        self.assertEqual(sess.structure_markdown, se.blocks_to_markdown(sblocks))
        ref_frames = se.single_shot_encode(self.enc_sess, se.mel_frontend(audio))
        ref_text_chk, _rj, ref_trace_chk = se.batch_tdt(self.tdt, ref_frames, return_trace=True)
        self.assertEqual(fb_text, ref_text_chk)
        self.assertEqual(sblocks, se.structure_from_tokens(ref_trace_chk))   # rebuilt from timed refined tokens
        v = se.validate_structure(fb_text, sblocks)
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(" ".join(sess.structure_exports()["txt"].split()), fb_text)
        self.assertIn("-->", sess.structure_exports()["srt"])
        self.assertEqual(fin.text, fb_text)
        self.assertEqual(sess.text, fb_text)
        # provisional pre-collapse display text is kept separately (it can be a prefix of the fallback text)
        self.assertTrue(sess.provisional_stream_text)
        self.assertEqual(fin.text, fb_text)
        self.assertEqual(fin.provisional_text, fin_ref.provisional_text)   # old streaming text kept, identical to ref
        self.assertTrue(fin.provisional_text)

    def test_structure_enabled_monotonic_and_feed_mel(self):
        audio = self.audio5
        s_on = self._session("U24", "running", structure_enabled=True)
        results, fin = _run_ticks(s_on, audio)
        raw_text = s_on.raw.replace("\u2581", " ").strip()
        sblocks = s_on.structure_blocks
        self.assertEqual(sblocks, se.structure_from_tokens(
            [{"piece": t.piece, "t_s": t.t_s, "frame": t.frame, "chunk": t.chunk}
             for c in ([c for r in results for c in r.chunks] + list(fin.chunks)) for t in c.tokens]))
        self.assertEqual(fin.structured_blocks, sblocks)
        self.assertEqual(fin.structured_markdown, se.blocks_to_markdown(sblocks))
        self.assertEqual(fin.structured_tail_raw, "")
        self.assertEqual(s_on.structure_tail_raw, "")
        self.assertTrue(se.validate_structure(raw_text, sblocks)["ok"])
        self.assertEqual(s_on.structure_version, fin.structured_version)
        vers = [r.structured_version for r in results if r.chunks]
        self.assertTrue(vers)
        self.assertTrue(all(v >= 1 for v in vers))
        self.assertEqual(vers, sorted(vers))
        ex = s_on.structure_exports()
        self.assertEqual(set(ex), {"txt", "md", "srt", "vtt", "json"})
        self.assertEqual(" ".join(ex["txt"].split()), s_on.text)
        # feed_mel + structure: finalizes the trailing fragment as a final sentence
        s_mel = self._session("U24", "running", structure_enabled=True)
        rm = s_mel.feed_mel(se.mel_frontend(audio))
        ffin = s_mel.finish()
        raw_mel_text = s_mel.text
        mel_toks = [{"piece": t.piece, "t_s": t.t_s, "frame": t.frame, "chunk": t.chunk}
                    for c in (list(rm.chunks) + list(ffin.chunks)) for t in c.tokens]
        self.assertEqual(s_mel.structure_blocks, se.structure_from_tokens(mel_toks))
        self.assertEqual(s_mel.structure_tail_raw, "")
        self.assertTrue(se.validate_structure(raw_mel_text, s_mel.structure_blocks)["ok"])
        self.assertEqual(ffin.structured_tail_raw, "")
        # finish idempotency keeps the finalized structure fields
        ffin2 = s_mel.finish()
        self.assertEqual(ffin2.structured_blocks, s_mel.structure_blocks)


if __name__ == "__main__":
    unittest.main()
