"""Pure tests for the opt-in U24H14 streaming preset.

No ONNX Runtime, model files, audio inference, downloads, or heavy_eval.lock.
Deterministic numpy fakes mirror tests/test_feature_dump.py.  The reference H14
loop below intentionally follows experiments/exp2e_negative_control.py:
steady Q16/A24 running normalization, then chunk 0 A16+mean and chunks >=1
A24+zero-pad.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import stateful_encoder as se  # noqa: E402


class _Info:
    def __init__(self, name):
        self.name = name
        self.shape = []


class _FakeEncoderSession:
    """Small deterministic stand-in for the 77/78-input combined graph."""

    def __init__(self, *, halo=True):
        self.halo = bool(halo)
        self._zero_cache = {}
        self._frost_core_q = 16
        self._frost_graph_opts = se.DEFAULT_GRAPH_OPTS + (("conv_halo",) if halo else ())
        self.calls = []

    def get_inputs(self):
        names = ["audio_signal", "length", "sub_start", "attn_mask", "cache_len"]
        if self.halo:
            names.append("halo_scale")
        names += [f"conv_state_{k}" for k in range(se.NL)]
        names += [f"past_key_{k}" for k in range(se.NL)]
        names += [f"past_value_{k}" for k in range(se.NL)]
        return [_Info(n) for n in names]

    def get_outputs(self):
        names = ["outputs", "encoded_lengths"]
        names += [f"conv_state_next_{k}" for k in range(se.NL)]
        names += [f"present_key_{k}" for k in range(se.NL)]
        names += [f"present_value_{k}" for k in range(se.NL)]
        return [_Info(n) for n in names]

    def _zeros(self, shape):
        arr = self._zero_cache.get(shape)
        if arr is None:
            arr = np.zeros(shape, dtype=np.float32)
            self._zero_cache[shape] = arr
        return arr

    def run(self, out_names, feeds):
        E = int(feeds["attn_mask"].shape[2])
        past_len = int(np.asarray(feeds["cache_len"]).reshape(()))
        T_total = past_len + E
        halo = float(np.asarray(feeds.get("halo_scale", 0.0)).reshape(()))
        # Make outputs sensitive to both window geometry and halo so the fake
        # cannot hide an incorrect schedule.  Values remain exactly repeatable.
        audio_bias = float(np.mean(feeds["audio_signal"], dtype=np.float64))
        base = np.arange(1, se.ENC_DIM + 1, dtype=np.float32) * 0.0002
        out = np.zeros((1, se.ENC_DIM, E), dtype=np.float32)
        for e in range(E):
            out[0, :, e] = base * float(e + 1 + past_len) + audio_bias + 0.125 * halo
        d = {"outputs": out, "encoded_lengths": np.array([E], dtype=np.int64)}
        for k in range(se.NL):
            d[f"conv_state_next_{k}"] = self._zeros((1, se.ENC_DIM, 4))
            d[f"present_key_{k}"] = self._zeros((1, 8, 128, T_total))
            d[f"present_value_{k}"] = self._zeros((1, 8, T_total, 128))
        self.calls.append({"E": E, "past_len": past_len, "halo": halo,
                           "audio_width": int(feeds["audio_signal"].shape[2])})
        order = [o.name for o in self.get_outputs()]
        return [d[nm] for nm in order]


class _FakeTDT:
    """Deterministic decoder/joiner; also usable as a patched TDTDecoder type."""

    BLANK = se.BLANK_ID

    def __init__(self, *args, **kwargs):
        self.tokens = [f"▁p{i}" for i in range(se.VOCAB)]
        self.call = 0

    def run_dec(self, token, states):
        out = np.full((1, 1, se.ENC_DIM), float(token) * 0.001, dtype=np.float32)
        return out, [states[0].copy(), states[1].copy()]

    def join(self, enc_frame, dec_out):
        i = self.call
        self.call += 1
        pattern = [(5, 1), (se.BLANK_ID, 1), (7, 0), (8, 2), (se.BLANK_ID, 2), (9, 3)]
        y, skip = pattern[i % len(pattern)]
        logits = np.full(se.VOCAB + se.N_DUR, -3.0, dtype=np.float32)
        logits[:se.VOCAB] = -2.0
        logits[y] = 1.5
        logits[(y + 1) % se.VOCAB] = 0.5
        logits[se.VOCAB + skip] = 3.0
        return logits


def _make_session(config="U24H14", *, rescue="off"):
    cfg = se.get_stream_config(config)
    ort_fake = _FakeEncoderSession(halo=True)
    enc = se.StatefulParakeetEncoder(
        ort_fake, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache,
        cache_window=cfg.cache_window, mask_mode=cfg.mask_mode,
        hide_lookahead_keys=cfg.hide_lookahead_keys, use_iobinding=False,
        conv_halo=cfg.conv_halo, chunk0_lookahead=cfg.chunk0_lookahead,
        chunk0_conv_halo=cfg.chunk0_conv_halo)
    inc = se.IncrementalTDT(_FakeTDT())
    sess = se.StatefulParakeetSession(enc, inc, normalizer="running", final_pass="off", rescue=rescue)
    return sess, ort_fake


def _normalized(raw):
    """The exp2e H14 normalizer: fixed steady Q16/A24 geometry, not A16 chunk 0."""
    r = se.RunningNormalizer()
    r.set_encoder_geometry(16, 24)
    return np.ascontiguousarray(np.concatenate([r.update(raw), r.flush()], axis=1))


def _chunk_signature(chunks, *, frames=True):
    out = []
    for c in chunks:
        row = (c.chunk, c.core, c.T_new, c.sub_start, c.cache_len_before, c.cache_len_after,
               c.pos_core, c.T_total, c.window_start_mel, c.window_end_mel, c.window_mel,
               c.emitted_before, c.emitted_after, c.conv_halo_scale)
        if frames:
            row += (c.frames.tobytes(),)
        out.append(row)
    return out


class _FactoryEncoder:
    """Recording encoder for from_pretrained wiring without importing ORT."""

    def __init__(self, session, **kwargs):
        self.session = session
        self.kwargs = dict(kwargs)
        self.core_q = int(kwargs["core_q"])
        self.lookahead = int(kwargs["lookahead"])
        self.chunk0_lookahead = kwargs.get("chunk0_lookahead")
        self.chunk0_conv_halo = kwargs.get("chunk0_conv_halo")
        self.left_cache = kwargs.get("left_cache")
        self.cache_window = kwargs.get("cache_window")
        self.conv_halo = kwargs.get("conv_halo")
        self.graph_opts = tuple(getattr(session, "_frost_graph_opts", ()))
        self._has_halo_graph = "conv_halo" in self.graph_opts
        self._policy = None

    def reset(self):
        self.n_chunks = 0

    def set_chunk_halo_policy(self, fn):
        self._policy = fn


class H14PresetTests(unittest.TestCase):
    def test_preset_values_and_legacy_defaults(self):
        cfg = se.get_stream_config("u24h14")
        self.assertIs(cfg, se.STREAM_CONFIGS["U24H14"])
        self.assertEqual((cfg.name, cfg.core_q, cfg.lookahead, cfg.left_cache, cfg.cache_window),
                         ("U24H14", 16, 24, 128, 128))
        self.assertEqual((cfg.conv_halo, cfg.chunk0_lookahead, cfg.chunk0_conv_halo),
                         ("none", 16, "mean"))
        self.assertEqual((cfg.mask_mode, cfg.hide_lookahead_keys), ("chunk_full", False))
        self.assertTrue(cfg.experimental)
        self.assertIn("Libri90 2.3577%", cfg.notes)
        self.assertEqual(se.DEFAULT_CONFIG, "U24")
        for name in ("U24", "U24H", "U20H", "U22H", "U24M", "U20M", "U16"):
            legacy = se.get_stream_config(name)
            self.assertIsNone(legacy.chunk0_lookahead, name)
            self.assertIsNone(legacy.chunk0_conv_halo, name)

    def test_exact_exp2e_h14_loop_equivalence(self):
        rng = np.random.default_rng(1401)
        raw = rng.normal(size=(se.N_MELS, 1000)).astype(np.float32)
        mel = _normalized(raw)

        integrated, _ = _make_session("U24H14")
        got = integrated.encoder.feed_mel(mel) + integrated.encoder.finish()

        # Verbatim mechanism of exp2e lookahead_for/halo_for/run_direct: start
        # with a steady U24 encoder, mutate A/halo immediately before each call,
        # and keep the Q16/A24-normalized full utterance in the encoder buffer.
        ref = se.StatefulParakeetEncoder(
            _FakeEncoderSession(halo=True), core_q=16, lookahead=24, left_cache=128,
            cache_window=128, mask_mode="chunk_full", hide_lookahead_keys=False,
            use_iobinding=False, conv_halo="none")
        ref.reset()
        ref.set_chunk_halo_policy(None)
        ref._mel = mel
        ref._mel_start = 0
        ref.n_mel = int(mel.shape[1])
        t_expected = (int(mel.shape[1]) + se.SUBSAMPLE - 1) // se.SUBSAMPLE
        expected = []
        while int(ref.cache_len) < t_expected:
            ci = int(ref.n_chunks)
            ref.lookahead = 16 if ci == 0 else 24
            ref.conv_halo = "mean" if ci == 0 else "none"
            ready_end = se.SUBSAMPLE * (int(ref.cache_len) + int(ref.core_q) + int(ref.lookahead))
            arg = None if int(ref.n_mel) >= ready_end else int(t_expected)
            expected.append(ref._run_chunk(arg))

        self.assertEqual(len(got), len(expected))
        self.assertEqual(_chunk_signature(got), _chunk_signature(expected))
        self.assertGreaterEqual(len(got), 3)
        self.assertEqual((got[0].T_new, got[0].core, got[0].window_end_mel, got[0].conv_halo_scale),
                         (32, 16, 256, 1.0))
        self.assertEqual((got[1].T_new, got[1].core, got[1].window_end_mel, got[1].conv_halo_scale),
                         (40, 16, 448, 0.0))
        self.assertEqual((got[2].T_new, got[2].window_end_mel, got[2].conv_halo_scale),
                         (40, 576, 0.0))
        # The public steady geometry is not destructively mutated by the ramp.
        self.assertEqual(integrated.encoder.lookahead, 24)

    def test_running_normalizer_steady_geometry_across_chunk0_ramp(self):
        sess, _ = _make_session("U24H14")
        r = sess.normalizer
        self.assertEqual((r._align_boundaries, r._align_base, r._align_block),
                         ((128, 192, 256, 320), 320, 128))
        self.assertEqual(r.geometry_schedule(16, 16), ((128, 192, 256), 256, 128))
        self.assertNotEqual((r._align_boundaries, r._align_base), r.geometry_schedule(16, 16)[:2])

        rng = np.random.default_rng(1402)
        raw = rng.normal(size=(se.N_MELS, 700)).astype(np.float32)
        reference = _normalized(raw)
        # Arbitrary raw splits must be byte-identical to exp2e's whole-input
        # normalized_running_mel(raw, core_q=16, lookahead=24).
        pieces = []
        pos = 0
        for n in (1, 127, 128, 63, 1, 64, 37, 91, 188):
            if pos >= raw.shape[1]:
                break
            out = r.update(raw[:, pos:min(raw.shape[1], pos + n)])
            pos += n
            if out.shape[1]:
                pieces.append(out)
        if pos < raw.shape[1]:
            out = r.update(raw[:, pos:])
            if out.shape[1]:
                pieces.append(out)
        pieces.append(r.flush())
        actual = np.ascontiguousarray(np.concatenate(pieces, axis=1))
        self.assertEqual(actual.tobytes(), reference.tobytes())

        r.reset()
        first = r.update(raw[:, :255])
        self.assertEqual((first.shape[1], r.count, r._pending.shape[1]), (192, 192, 63))
        ramp = r.update(raw[:, 255:256])
        self.assertEqual((ramp.shape[1], r.count, r._pending.shape[1]), (64, 256, 0))
        # The extra 320 anchor belongs to steady A24, not the A16 first window.
        self.assertEqual(r.update(raw[:, 256:320]).shape, (se.N_MELS, 64))
        self.assertEqual(r.update(raw[:, 320:448]).shape, (se.N_MELS, 128))
        self.assertEqual((r.count, r._pending.shape[1]), (448, 0))

    def test_rescue_auto_uses_h14_schedule_and_composes_halo(self):
        rng = np.random.default_rng(1403)
        raw = rng.normal(size=(se.N_MELS, 600)).astype(np.float32)
        mel = _normalized(raw)
        sess, _ = _make_session("U24H14", rescue="auto")
        self.assertEqual(sess.rescue_mode, "rewind")
        self.assertTrue(sess.rescue_enabled)

        # Exercise the real rescue driver (normalized history supplied directly;
        # no audio frontend or inference).  Its chunk-0 full-window boundary
        # must be 256, followed by steady A24 boundaries 448 and 576.
        sess._mode = "audio"
        sess._raw_mel = raw.copy()
        sess._rescue_hist_append(mel)
        sess._rescue_drive_available()
        sess._rescue_finish_tail()
        chunks = sess.chunks
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual([c.T_new for c in chunks[:3]], [32, 40, 40])
        self.assertEqual([c.window_end_mel for c in chunks[:3]], [256, 448, 576])
        self.assertEqual([c.conv_halo_scale for c in chunks], [1.0] + [0.0] * (len(chunks) - 1))
        self.assertEqual(sess.rescue_count, 0)

        # A rescue quarantine overrides steady zero-pad from its rewind point;
        # before any rescue, chunk 0 mean and steady none come from the preset.
        enc = sess.encoder
        enc.n_chunks = 0
        self.assertEqual((enc._lookahead_for_chunk(), enc._halo_mode_for_chunk()), (16, "mean"))
        enc.n_chunks = 1
        self.assertEqual((enc._lookahead_for_chunk(), enc._halo_mode_for_chunk()), (24, "none"))
        sess._rescue_count = 1
        sess._rescue_active_from = 1
        self.assertEqual(enc._halo_mode_for_chunk(), "mean")
        enc.n_chunks = 0
        self.assertEqual(enc._halo_mode_for_chunk(), "mean")  # pre-rewind chunk 0 keeps H14 warmup
        sess._rescue_active_from = 0
        self.assertEqual(enc._halo_mode_for_chunk(), "mean")
        snap = enc.snapshot_state()
        enc.n_chunks = 9
        enc.restore_state(snap)
        self.assertEqual(enc._lookahead_for_chunk(), 16)

    def test_default_u24_bit_identical_with_default_off_fields(self):
        rng = np.random.default_rng(1404)
        mel = rng.normal(size=(se.N_MELS, 1000)).astype(np.float32)

        configured, _ = _make_session("U24")
        # Explicit legacy constructor: this is the pre-H14 fixed-A code path's
        # configuration, with both new options left at their defaults.
        legacy_enc = se.StatefulParakeetEncoder(
            _FakeEncoderSession(halo=True), core_q=16, lookahead=24, left_cache=128,
            cache_window=128, mask_mode="chunk_full", hide_lookahead_keys=False,
            use_iobinding=False, conv_halo="none")
        legacy = se.StatefulParakeetSession(
            legacy_enc, se.IncrementalTDT(_FakeTDT()), normalizer="running",
            final_pass="off", rescue="off")

        a = configured.feed_mel(mel)
        af = configured.finish()
        b = legacy.feed_mel(mel)
        bf = legacy.finish()
        ca = list(a.chunks) + list(af.chunks)
        cb = list(b.chunks) + list(bf.chunks)
        self.assertEqual(_chunk_signature(ca), _chunk_signature(cb))
        self.assertEqual(configured.text, legacy.text)
        self.assertEqual(configured.raw, legacy.raw)
        self.assertEqual([t.piece for t in configured.tokens], [t.piece for t in legacy.tokens])
        self.assertEqual(af.text_source, bf.text_source)
        self.assertTrue(all(c.conv_halo_scale == 0.0 for c in ca))
        full = [c for c in ca if c.window_end_mel == c.pos_core + se.SUBSAMPLE * (16 + 24)]
        self.assertGreaterEqual(len(full), 6)
        self.assertTrue(all(c.T_new == 40 for c in full))
        self.assertIsNone(configured.encoder.chunk0_lookahead)
        self.assertIsNone(configured.encoder.chunk0_conv_halo)
        self.assertEqual([configured.encoder._lookahead_for_chunk(i) for i in range(8)], [24] * 8)

    def test_from_pretrained_wires_preset_without_ort(self):
        builds = []

        def build(*args, **kwargs):
            builds.append((args, dict(kwargs)))
            fake = _FakeEncoderSession(halo=True)
            fake._frost_graph_opts = tuple(kwargs["graph_opts"])
            fake._frost_core_q = int(kwargs["lookahead_q"])
            return fake

        with mock.patch.object(se, "StatefulParakeetEncoder", _FactoryEncoder), \
                mock.patch.object(se, "TDTDecoder", _FakeTDT), \
                mock.patch.object(se, "build_encoder_session", side_effect=build):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                h14 = se.StatefulParakeetSession.from_pretrained("U24H14", rescue="off")
                u24 = se.StatefulParakeetSession.from_pretrained("U24", rescue="off")

        self.assertEqual(h14.encoder.kwargs["chunk0_lookahead"], 16)
        self.assertEqual(h14.encoder.kwargs["chunk0_conv_halo"], "mean")
        self.assertEqual(h14.encoder.kwargs["lookahead"], 24)
        self.assertIn("conv_halo", builds[0][1]["graph_opts"])
        self.assertEqual((h14.normalizer._align_boundaries, h14.normalizer._align_base),
                         ((128, 192, 256, 320), 320))
        self.assertIsNone(u24.encoder.kwargs["chunk0_lookahead"])
        self.assertIsNone(u24.encoder.kwargs["chunk0_conv_halo"])
        self.assertNotIn("conv_halo", builds[1][1]["graph_opts"])

    def test_full_libri_cli_accepts_h14_and_rescue_auto(self):
        from experiments import full_libri_bench as bench

        sess, _ = _make_session("U24H14", rescue="auto")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "libri_full_h14.json"
            ckpt = root / "libri_h14_ckpt"
            argv = ["--libri-dir", str(root), "--ckpt-dir", str(ckpt), "--out-json", str(out),
                    "--splits", "", "--config", "U24H14", "--rescue", "auto"]
            with mock.patch.object(bench, "get_whisper_normalizer", return_value=lambda x: x), \
                    mock.patch.object(bench.StatefulParakeetSession, "from_pretrained", return_value=sess) as factory:
                self.assertEqual(bench.main(argv), 0)
            self.assertEqual(factory.call_args.kwargs["config"], "U24H14")
            self.assertEqual(factory.call_args.kwargs["rescue"], "auto")
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["config"]["config_name"], "U24H14")
            signature = json.loads((ckpt / "run_signature.json").read_text(encoding="utf-8"))
            self.assertEqual(signature["config"], "U24H14")
            self.assertEqual(signature["lookahead"], 24)
            self.assertEqual(signature["rescue"], "rewind")


if __name__ == "__main__":
    unittest.main()
