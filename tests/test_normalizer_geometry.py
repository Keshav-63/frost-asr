"""Unit tests for generalized ``RunningNormalizer`` encoder geometry and preview.

Covers Task 0.5 of docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md:

* legacy schedules U24/U20H/U22H/M8/U8 stay bit-identical to the pre-change
  block-Welford behavior;
* ``delta_norm(c) == 0`` for every target ``(Q, A)`` geometry (the normalizer
  releases normalized frames exactly when the encoder's next full window is
  ready);
* ``preview_normalize`` is read-only (never mutates spine Welford / pending /
  geometry state), handles ``count == 0`` and ``blend_tail``, and is
  chunk-split invariant.

Pure numpy tests: no ORT / model loading.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import stateful_encoder as se  # noqa: E402

TARGET_Q = (2, 4, 8, 12, 16, 20, 24, 32)
TARGET_A = (4, 6, 8, 16, 20, 22, 24, 32, 48, 64, 96)

# Exact pre-change schedules that must stay bit-identical:
# (Q, A) -> (early boundaries, base, steady block)
LEGACY = {
    (16, 24): ((128, 192, 256, 320), 320, 128),  # U24 / U24H / U24M
    (16, 20): ((128, 192, 256, 288), 288, 128),  # U20H / U20M
    (16, 22): ((128, 192, 256, 304), 304, 128),  # U22H
    (16, 8): ((128, 192, 256, 320), 320, 128),   # M8 / U8 provisional presets
}


def _reference_next_boundary(boundaries, base, block, pos):
    for b in boundaries:
        if pos < b:
            return b
    return base + ((pos - base) // block + 1) * block


def _reference_running_output(raw, boundaries, base, block, eps=1e-5):
    """Copy of the pre-change ``RunningNormalizer.update + flush`` behavior."""
    count = 0
    mean = np.zeros(se.N_MELS, dtype=np.float64)
    m2 = np.zeros(se.N_MELS, dtype=np.float64)

    def process_block(block_arr):
        nonlocal count, mean, m2
        blk = np.asarray(block_arr, dtype=np.float64)
        m = blk.shape[1]
        bmean = blk.mean(axis=1)
        bm2 = ((blk - bmean[:, None]) ** 2).sum(axis=1)
        n0 = count
        n1 = n0 + m
        delta = bmean - mean
        mean = mean + delta * (m / n1)
        m2 = m2 + bm2 + delta * delta * (n0 * m / n1)
        count = n1
        var = m2 / count
        return ((blk - mean[:, None]) / (np.sqrt(np.maximum(var, 0.0))[:, None] + eps)).astype(np.float32)

    pending = np.ascontiguousarray(raw, dtype=np.float32)
    outs = []
    while pending.shape[1] > 0:
        need = _reference_next_boundary(boundaries, base, block, count) - count
        if pending.shape[1] < need:
            break
        blk = pending[:, :need]
        pending = np.ascontiguousarray(pending[:, need:], dtype=np.float32)
        outs.append(process_block(blk))
    if pending.shape[1] > 0:
        outs.append(process_block(pending))
    if not outs:
        return np.zeros((se.N_MELS, 0), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(outs, axis=1), dtype=np.float32)


def _chunked_output(r, raw, sizes):
    outs = []
    pos = 0
    for size in sizes:
        if pos >= raw.shape[1]:
            break
        end = min(raw.shape[1], pos + size)
        o = r.update(raw[:, pos:end])
        if o.shape[1]:
            outs.append(o)
        pos = end
    if pos < raw.shape[1]:
        o = r.update(raw[:, pos:])
        if o.shape[1]:
            outs.append(o)
    fl = r.flush()
    if fl.shape[1]:
        outs.append(fl)
    if not outs:
        return np.zeros((se.N_MELS, 0), dtype=np.float32)
    return np.concatenate(outs, axis=1)


def _state_snapshot(r):
    return {
        "count": int(r.count),
        "mean": r.mean.copy(),
        "m2": r.m2.copy(),
        "var": r.var.copy(),
        "pending": r._pending.copy(),
        "bounds": r._align_boundaries,
        "base": r._align_base,
        "block": r._align_block,
        "eps": float(r.eps),
    }


def _assert_state_unchanged(tc, r, before):
    tc.assertEqual(int(r.count), before["count"])
    tc.assertTrue(np.array_equal(r.mean, before["mean"]))
    tc.assertEqual(r.mean.dtype, before["mean"].dtype)
    tc.assertTrue(np.array_equal(r.m2, before["m2"]))
    tc.assertEqual(r.m2.dtype, before["m2"].dtype)
    tc.assertTrue(np.array_equal(r.var, before["var"]))
    tc.assertTrue(np.array_equal(r._pending, before["pending"]))
    tc.assertEqual(r._pending.dtype, before["pending"].dtype)
    tc.assertEqual(
        (r._align_boundaries, r._align_base, r._align_block),
        (before["bounds"], before["base"], before["block"]),
    )
    tc.assertEqual(float(r.eps), before["eps"])


def _manual_blend(tail, n0, mean0, m20, eps):
    blk = np.asarray(tail, dtype=np.float64)
    m = blk.shape[1]
    bmean = blk.mean(axis=1)
    bm2 = ((blk - bmean[:, None]) ** 2).sum(axis=1)
    n1 = n0 + m
    delta = bmean - mean0
    mean = mean0 + delta * (m / n1)
    m2 = m20 + bm2 + delta * delta * (n0 * m / n1)
    var = m2 / n1
    return ((blk - mean[:, None]) / (np.sqrt(np.maximum(var, 0.0))[:, None] + eps)).astype(np.float32)


class NormalizerGeometryTests(unittest.TestCase):
    def test_normalizer_legacy_geometry_bit_identical(self):
        rng = np.random.default_rng(1234)
        raw = rng.normal(size=(se.N_MELS, 1500)).astype(np.float32)

        # Constructor default (no set_encoder_geometry) = historical U24 schedule.
        r_def = se.RunningNormalizer()
        self.assertEqual(
            (r_def._align_boundaries, r_def._align_base, r_def._align_block),
            ((128, 192, 256, 320), 320, 128),
        )
        default_out = np.concatenate([r_def.update(raw), r_def.flush()], axis=1)
        reference_u24 = _reference_running_output(raw, (128, 192, 256, 320), 320, 128)
        self.assertEqual(default_out.tobytes(), reference_u24.tobytes())

        for (q, a), (bounds, base, block) in LEGACY.items():
            r = se.RunningNormalizer()
            r.set_encoder_geometry(q, a)
            self.assertEqual(
                (r._align_boundaries, r._align_base, r._align_block),
                (bounds, base, block),
                f"legacy schedule changed for Q={q}, A={a}",
            )
            # _next_boundary must match the old strict-boundary schedule everywhere.
            for pos in (0, 1, 127, 128, 191, 192, 255, 256, 287, 288, 303, 304,
                        319, 320, 384, 415, 416, 447, 448, 575, 576, 1499):
                self.assertEqual(
                    r._next_boundary(pos),
                    _reference_next_boundary(bounds, base, block, pos),
                    f"_next_boundary({pos}) changed for Q={q}, A={a}",
                )
            actual = np.concatenate([r.update(raw), r.flush()], axis=1)
            reference = _reference_running_output(raw, bounds, base, block)
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.shape, raw.shape)
            self.assertTrue(np.array_equal(actual, reference), f"normalized output drifted for Q={q}, A={a}")
            self.assertEqual(actual.tobytes(), reference.tobytes())

            # Arbitrary chunk splits remain bit-exact vs the legacy whole-input output.
            r2 = se.RunningNormalizer()
            r2.set_encoder_geometry(q, a)
            split = _chunked_output(r2, raw, (37, 91, 1, 173, 64, 128, 3, 257, 512))
            self.assertEqual(split.tobytes(), reference.tobytes(), f"chunk-split drift for Q={q}, A={a}")

    def test_normalizer_delta_norm_zero_for_target_geometries(self):
        rng = np.random.default_rng(2026)
        max_chunks = 16
        max_end = max(se.SUBSAMPLE * (max_chunks * q + a) for q in TARGET_Q for a in TARGET_A)
        raw = rng.normal(size=(se.N_MELS, max_end)).astype(np.float32)

        for q in TARGET_Q:
            for a in TARGET_A:
                r = se.RunningNormalizer()
                r.set_encoder_geometry(q, a)
                if (q, a) not in LEGACY:
                    bounds, base, block = r._align_boundaries, r._align_base, r._align_block
                    self.assertEqual(base, se.SUBSAMPLE * (q + a), f"first boundary != 8*(Q+A) for Q={q}, A={a}")
                    self.assertEqual(bounds[-1], base)
                    self.assertEqual(block, math.gcd(se.SUBSAMPLE * q, 128), f"block rule failed for Q={q}, A={a}")
                    self.assertEqual((se.SUBSAMPLE * q) % block, 0, f"block does not divide 8Q for Q={q}, A={a}")
                prev = 0
                total = 0
                for c in range(max_chunks):
                    # end_mel(c) = 8*((c+1)*Q + A), from StatefulParakeetEncoder._full_window_ready.
                    end = se.SUBSAMPLE * ((c + 1) * q + a)
                    # Release schedule checked with the code's own strict next-boundary helper.
                    release = r._next_boundary(end - 1)
                    self.assertEqual(
                        release, end,
                        f"delta_norm({c}) != 0 for Q={q}, A={a}: end={end}, release={release}",
                    )
                    # Measured by actually feeding raw mel up to the chunk threshold: at the
                    # threshold the normalizer must have released exactly `end` frames and
                    # hold no pending partial block (same method as update()).
                    out = r.update(raw[:, prev:end])
                    total += out.shape[1]
                    self.assertEqual(total, end, f"released {total} != {end} at chunk {c} for Q={q}, A={a}")
                    self.assertEqual(r.count, end, f"count {r.count} != {end} at chunk {c} for Q={q}, A={a}")
                    self.assertEqual(r._pending.shape[1], 0, f"pending left at chunk {c} for Q={q}, A={a}")
                    prev = end

    def test_normalizer_preview_readonly_correct_count_and_prior(self):
        rng = np.random.default_rng(7)
        raw = rng.normal(size=(se.N_MELS, 350)).astype(np.float32)
        r = se.RunningNormalizer()
        r.set_encoder_geometry(16, 20)
        released = r.update(raw)
        self.assertEqual(released.shape, (se.N_MELS, 288))
        self.assertEqual(r.count, 288)
        self.assertEqual(r._pending.shape[1], 62)

        tail = rng.normal(loc=2.5, scale=3.0, size=(se.N_MELS, 19)).astype(np.float32)
        before = _state_snapshot(r)
        snap = r.stats_snapshot()
        self.assertEqual(snap["count"], before["count"])
        self.assertTrue(np.array_equal(snap["mean"], before["mean"]))
        self.assertTrue(np.array_equal(snap["m2"], before["m2"]))
        self.assertTrue(np.array_equal(snap["var"], before["var"]))
        # stats_snapshot returns copies: mutating it must not touch the spine.
        snap["count"] = 999
        snap["mean"][:] = 42.0
        snap["m2"][:] = -1.0
        snap["var"][:] = 0.0
        _assert_state_unchanged(self, r, before)

        # count > 0: frozen current stats, exact formula/dtype.
        p = r.preview_normalize(tail)
        self.assertEqual(p.dtype, np.float32)
        self.assertEqual(p.shape, tail.shape)
        exp_var = before["m2"] / before["count"]
        exp = ((tail.astype(np.float64) - before["mean"][:, None]) /
               (np.sqrt(np.maximum(exp_var, 0.0))[:, None] + r.eps)).astype(np.float32)
        self.assertTrue(np.array_equal(p, exp))
        self.assertEqual(p.tobytes(), exp.tobytes())
        _assert_state_unchanged(self, r, before)

        # Empty tail -> [128, 0] float32, still no mutation.
        p0 = r.preview_normalize(np.zeros((se.N_MELS, 0), dtype=np.float32))
        self.assertEqual((p0.dtype, p0.shape), (np.float32, (se.N_MELS, 0)))
        _assert_state_unchanged(self, r, before)

        # count == 0: sensible prior mean 0 / variance 1 (not division by eps).
        r0 = se.RunningNormalizer()
        self.assertEqual(r0.count, 0)
        base0 = _state_snapshot(r0)
        p_cold = r0.preview_normalize(tail)
        exp_cold = ((tail.astype(np.float64) - 0.0) / (np.sqrt(1.0) + r0.eps)).astype(np.float32)
        self.assertEqual(p_cold.dtype, np.float32)
        self.assertTrue(np.array_equal(p_cold, exp_cold))
        _assert_state_unchanged(self, r0, base0)

        # Optional blend_tail=True locally updates copies only.
        p_blend = r.preview_normalize(tail, blend_tail=True)
        exp_blend = _manual_blend(tail, before["count"], before["mean"], before["m2"], r.eps)
        self.assertTrue(np.array_equal(p_blend, exp_blend))
        self.assertEqual(p_blend.dtype, np.float32)
        _assert_state_unchanged(self, r, before)

        r1 = se.RunningNormalizer()
        base1 = _state_snapshot(r1)
        p_blend_cold = r1.preview_normalize(tail, blend_tail=True)
        exp_blend_cold = _manual_blend(tail, 0, r1.mean.copy(), r1.m2.copy(), r1.eps)
        self.assertTrue(np.array_equal(p_blend_cold, exp_blend_cold))
        _assert_state_unchanged(self, r1, base1)

        with self.assertRaises(ValueError):
            r.preview_normalize(np.zeros((64, 4), dtype=np.float32))

    def test_normalizer_preview_chunk_split_invariance(self):
        rng = np.random.default_rng(11)
        raw = rng.normal(size=(se.N_MELS, 1200)).astype(np.float32)
        tail = np.ascontiguousarray(raw[:, 1100:1163])
        for q, a in ((16, 24), (16, 20), (16, 22), (16, 8), (8, 6), (32, 96), (4, 4)):
            r = se.RunningNormalizer()
            r.set_encoder_geometry(q, a)
            r.update(raw[:, :1100])
            self.assertGreater(r.count, 0, f"expected finalized stats for Q={q}, A={a}")
            before = _state_snapshot(r)
            full = r.preview_normalize(tail)
            # Arbitrary chunk splits concatenate to exactly the full-tail preview.
            parts = []
            pos = 0
            for size in (1, 7, 2, 13, 5, 29, 6):
                if pos >= tail.shape[1]:
                    break
                end = min(tail.shape[1], pos + size)
                parts.append(r.preview_normalize(tail[:, pos:end]))
                pos = end
            if pos < tail.shape[1]:
                parts.append(r.preview_normalize(tail[:, pos:]))
            split = np.concatenate(parts, axis=1)
            self.assertEqual(full.tobytes(), split.tobytes(), f"chunk-split preview drift for Q={q}, A={a}")
            # Per-frame normalization with the same frozen spine stats is bit-exact.
            per_frame = np.concatenate([r.preview_normalize(tail[:, i:i + 1]) for i in range(tail.shape[1])], axis=1)
            self.assertEqual(full.tobytes(), per_frame.tobytes())
            snap = r.stats_snapshot()
            exp = ((tail.astype(np.float64) - snap["mean"][:, None]) /
                   (np.sqrt(np.maximum(snap["var"], 0.0))[:, None] + r.eps)).astype(np.float32)
            self.assertEqual(full.tobytes(), exp.tobytes())
            _assert_state_unchanged(self, r, before)

    def test_normalizer_preview_does_not_perturb_future_updates(self):
        rng = np.random.default_rng(23)
        raw = rng.normal(size=(se.N_MELS, 900)).astype(np.float32)
        r_ref = se.RunningNormalizer()
        r_ref.set_encoder_geometry(16, 20)
        r_prev = se.RunningNormalizer()
        r_prev.set_encoder_geometry(16, 20)
        a1 = r_ref.update(raw[:, :300])
        a2 = r_prev.update(raw[:, :300])
        self.assertEqual(a1.tobytes(), a2.tobytes())
        # Preview arbitrary tails (including pending frames) on r_prev only.
        r_prev.preview_normalize(raw[:, 100:170])
        r_prev.preview_normalize(raw[:, 300:330], blend_tail=True)
        r_prev.stats_snapshot()["mean"][:] = 123.0
        b1 = np.concatenate([r_ref.update(raw[:, 300:900]), r_ref.flush()], axis=1)
        b2 = np.concatenate([r_prev.update(raw[:, 300:900]), r_prev.flush()], axis=1)
        self.assertEqual(b1.tobytes(), b2.tobytes())
        self.assertEqual(int(r_ref.count), int(r_prev.count))


if __name__ == "__main__":
    unittest.main()
