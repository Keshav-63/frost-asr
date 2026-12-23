"""Pure-numpy tests for Exp 1D.1 :class:`RelPosSliceCache`.

No ORT session, model inference, heavy_eval lock, or network access is used.  The
optional cached wave-12 asset contains only numpy parameters; its integer prefix
pipeline is emulated locally exactly as in tests/test_mtkv_relpos_slice.py.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream.relpos_slice_cache import RelPosSliceCache  # noqa: E402

TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
LINPOS_NPZ = TMP / "wave12" / "gs_linpos_params.npz"
REL_POS_HALF = 5000
T_MAX = 168


def _direct_table(table: np.ndarray, T_total: int, cols: int | None = None) -> np.ndarray:
    """Direct [1,T,1024] -> reshape -> transpose emulation, optionally used prefix only."""
    T_total = int(T_total)
    width = 2 * T_total - 1 if cols is None else int(cols)
    start = REL_POS_HALF - T_total
    return np.ascontiguousarray(
        table[start:start + width].reshape(width, 8, 128).transpose(1, 2, 0)[None])


def _dql(x: np.ndarray):
    """ONNX DynamicQuantizeLinear params for a float32 tensor (global min/max, uint8)."""
    xmin = np.float32(min(float(x.min()), 0.0))
    xmax = np.float32(max(float(x.max()), 0.0))
    scale = np.float32((xmax - xmin) / np.float32(255.0))
    if scale == 0:
        return scale, np.uint8(0)
    zp = np.uint8(np.clip(np.round(-xmin / scale), 0, 255))
    return scale, zp


class _LinPosEmulator:
    """Numpy prefix emulation, previously validated maxabs==0 against the ORT prefix."""

    def __init__(self, buf: np.ndarray, W: np.ndarray, wzp: int, wscale: np.float32):
        self.b0 = np.ascontiguousarray(buf)[0]
        self.W = np.asarray(W, dtype=np.uint8)
        self.wzp = int(wzp)
        self.wscale = np.float32(wscale)

    def project(self, T: int) -> np.ndarray:
        T = int(T)
        sl = self.b0[REL_POS_HALF - T:REL_POS_HALF + T - 1, :]
        scale, zp = _dql(sl)
        q = np.clip(np.round(sl / scale) + float(zp), 0, 255).astype(np.uint8)
        qf = q.astype(np.int32) - int(zp)
        mm = qf @ (self.W.astype(np.int32) - self.wzp)
        out = (mm.astype(np.float32) * np.float32(scale * self.wscale)).astype(np.float32)
        return out.reshape(2 * T - 1, 8, 128).transpose(1, 2, 0)[None]


def _mtkv_ramp_geometries():
    """Warmup then past_len=16..128 ramp/steady geometries, in execution order."""
    out = [(E, 0, E) for E in range(10, 40, 4)] + [(40, 0, 40)]
    for past in range(16, 129, 16):
        out.extend((E, past, past + E) for E in (28, 32, 36, 40))
    return out


class TestRelPosSliceCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261223)
        cls.table = rng.standard_normal((9999, 1024)).astype(np.float32)
        cls.P_max = _direct_table(cls.table, T_MAX)

    def test_synthetic_used_slice_full_geometry_sweep(self):
        """Bit-exact for all 33*129=4257 eligible (E,past_len) geometries."""
        cache = RelPosSliceCache(self.P_max, max_entries=0)
        n_checked = 0
        for past in range(129):
            for E in range(8, 41):
                T_total = past + E
                M = T_total + E - 1
                got = cache.get(E, T_total)
                direct = _direct_table(self.table, T_total, M)
                self.assertEqual(got.shape, (1, 8, 128, M))
                self.assertTrue(got.flags.c_contiguous)
                self.assertTrue(np.array_equal(got, direct), f"E={E} past={past} T={T_total}")
                n_checked += 1
        self.assertEqual(n_checked, 4257)
        st = cache.stats()
        self.assertEqual(st["hits"], n_checked)
        self.assertEqual(st["misses"], 0)
        self.assertEqual(st["direct_compute"], 0)
        self.assertEqual(st["lru_misses"], n_checked)
        self.assertEqual(st["entries"], 0)
        self.assertEqual(st["cache_bytes"], 0)
        # full-used=(2T-1)-(T+E-1)=T-E=past_len columns, 4096 bytes/column/layer.
        self.assertEqual(st["bytes_saved_estimate"], 33 * sum(range(129)) * 4096)

    def test_full_slice_multilayer_and_status(self):
        P2 = np.ascontiguousarray(-self.P_max)
        cache = RelPosSliceCache([self.P_max, P2], max_entries=8)
        for E, past in ((8, 0), (10, 0), (17, 3), (28, 128), (32, 128), (36, 128), (40, 128)):
            T_total = past + E
            used, direct_flag = cache.get_with_status(E, T_total)
            self.assertFalse(direct_flag)
            self.assertIsInstance(used, list)
            self.assertEqual(len(used), 2)
            M = T_total + E - 1
            direct_used = _direct_table(self.table, T_total, M)
            self.assertTrue(np.array_equal(used[0], direct_used))
            self.assertTrue(np.array_equal(used[1], -direct_used))
            full = cache.get(E, T_total, used=False)
            direct_full = _direct_table(self.table, T_total)
            self.assertEqual(full[0].shape, (1, 8, 128, 2 * T_total - 1))
            self.assertTrue(np.array_equal(full[0], direct_full))
            self.assertTrue(np.array_equal(full[1], -direct_full))
        st = cache.stats()
        self.assertEqual(st["hits"], 14)
        self.assertEqual(st["misses"], 0)
        self.assertEqual(st["n_layers"], 2)
        self.assertFalse(st["single_array"])
        self.assertLessEqual(st["entries"], 8)

    def test_t67_and_beyond_max_refuse_direct_compute(self):
        cache = RelPosSliceCache(self.P_max)
        # The only T<8 geometries in E=6..40, past=0..128; synthetic values would
        # slice exactly, but the real model's DQL lattice makes these unsafe.
        for E, past in ((6, 0), (7, 0), (6, 1)):
            T_total = past + E
            got, direct_flag = cache.get_with_status(E, T_total)
            self.assertIsNone(got)
            self.assertTrue(direct_flag)
        got, direct_flag = cache.get_with_status(40, 129 + 40)  # T=169 > T_max=168
        self.assertIsNone(got)
        self.assertTrue(direct_flag)
        self.assertIsNone(cache.get(1, 1))
        st = cache.stats()
        self.assertEqual(st["hits"], 0)
        self.assertEqual(st["misses"], 5)
        self.assertEqual(st["direct_compute"], 5)
        self.assertEqual(st["lru_misses"], 0)
        self.assertEqual(st["entries"], 0)

    def test_lru_recency_eviction_and_clear(self):
        cache = RelPosSliceCache(self.P_max, max_entries=2)
        cache.get(8, 8)
        cache.get(8, 9)
        self.assertEqual(cache.stats()["lru_keys"], [(8, 8, True), (9, 8, True)])
        cache.get(8, 8)  # refresh (T=8,E=8), making (T=9,E=8) oldest
        cache.get(8, 10)
        st = cache.stats()
        self.assertEqual(st["lru_keys"], [(8, 8, True), (10, 8, True)])
        self.assertEqual(st["evictions"], 1)
        self.assertEqual(st["lru_hits"], 1)
        self.assertEqual(st["lru_misses"], 3)
        cache.clear()
        st = cache.stats()
        self.assertEqual(st["entries"], 0)
        self.assertEqual(st["cache_bytes"], 0)
        self.assertEqual(st["max_buffer_bytes"], self.P_max.nbytes)
        self.assertEqual(st["hits"], 4)  # clear() does not reset cumulative counters

    def test_byte_bound_and_oversized_entry(self):
        # E=8,T=8 -> 15 columns; E=8,T=9 -> 16 columns.  One max-sized entry
        # fits, but retaining both exceeds the cap and evicts the oldest.
        cap = 16 * 4096
        cache = RelPosSliceCache(self.P_max, max_entries=8, max_cache_bytes=cap)
        cache.get(8, 8)
        cache.get(8, 9)
        st = cache.stats()
        self.assertEqual(st["entries"], 1)
        self.assertEqual(st["lru_keys"], [(9, 8, True)])
        self.assertEqual(st["cache_bytes"], cap)
        self.assertEqual(st["evictions"], 1)

        tiny = RelPosSliceCache(self.P_max, max_entries=8, max_cache_bytes=15 * 4096 - 1)
        got = tiny.get(8, 8)
        self.assertEqual(got.shape, (1, 8, 128, 15))
        tiny.get(8, 8)
        st = tiny.stats()
        self.assertEqual(st["entries"], 0)
        self.assertEqual(st["uncacheable"], 2)
        self.assertEqual(st["lru_hits"], 0)
        self.assertEqual(st["lru_misses"], 2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            RelPosSliceCache([])
        with self.assertRaises(ValueError):
            RelPosSliceCache(np.zeros((1, 8, 128, 16), dtype=np.float32))  # even T_rel
        with self.assertRaises(ValueError):
            RelPosSliceCache(np.zeros((1, 8, 127, 15), dtype=np.float32))
        with self.assertRaises(ValueError):
            RelPosSliceCache(np.zeros((1, 8, 128, 15), dtype=np.float64))
        with self.assertRaises(ValueError):
            RelPosSliceCache(np.zeros((1, 8, 128, 30), dtype=np.float32)[..., ::2])
        with self.assertRaises(ValueError):
            RelPosSliceCache([self.P_max, self.P_max[..., :31]])
        cache = RelPosSliceCache(self.P_max)
        with self.assertRaises(ValueError):
            cache.get(0, 8)
        with self.assertRaises(ValueError):
            cache.get(9, 8)  # negative past_len
        self.assertEqual(cache.stats()["misses"], 0)

    @unittest.skipUnless(LINPOS_NPZ.exists(), "cached wave-12 linpos params asset not present")
    def test_cached_pos_buffer_full_grid_and_dql_lattice(self):
        with np.load(LINPOS_NPZ, allow_pickle=False) as z:
            table = np.ascontiguousarray(z["pos_buffer"])[0]
        self.assertEqual(table.shape, (9999, 1024))
        P_max = _direct_table(table, T_MAX)
        cache = RelPosSliceCache(P_max, max_entries=0)
        for past in range(129):
            for E in range(8, 41):
                T_total = past + E
                M = T_total + E - 1
                got = cache.get(E, T_total)
                direct = _direct_table(table, T_total, M)
                self.assertTrue(np.array_equal(got, direct), f"raw E={E} past={past}")
        st = cache.stats()
        self.assertEqual((st["hits"], st["misses"]), (4257, 0))

        # Independently establish the fixed DQL lattice for every direct T>=8.
        ref_scale, ref_zp = _dql(table[REL_POS_HALF - T_MAX:REL_POS_HALF + T_MAX - 1])
        self.assertEqual(int(ref_zp), 127)
        self.assertEqual(float(ref_scale), 0.007843137718737125)
        for T_total in range(8, T_MAX + 1):
            scale, zp = _dql(table[REL_POS_HALF - T_total:REL_POS_HALF + T_total - 1])
            self.assertEqual((float(scale), int(zp)), (float(ref_scale), int(ref_zp)), f"T={T_total}")
        for T_total in (6, 7):
            scale, zp = _dql(table[REL_POS_HALF - T_total:REL_POS_HALF + T_total - 1])
            self.assertNotEqual(float(scale), float(ref_scale))
            self.assertEqual(int(zp), 127)

    @unittest.skipUnless(LINPOS_NPZ.exists(), "cached wave-12 linpos params asset not present")
    def test_cached_projection_mtkv_warmup_ramp_and_steady(self):
        with np.load(LINPOS_NPZ, allow_pickle=False) as z:
            buf = np.ascontiguousarray(z["pos_buffer"])
            W0 = np.ascontiguousarray(z["W_0"])
            wz0 = int(np.asarray(z["wzp_0"]).reshape(-1)[0])
            ws0 = np.float32(np.asarray(z["wscale_0"]).reshape(-1)[0])
        emu = _LinPosEmulator(buf, W0, wz0, ws0)
        # LinPosCache stores ORT prefix outputs with np.ascontiguousarray.
        P_max = np.ascontiguousarray(emu.project(T_MAX))
        cache = RelPosSliceCache(P_max, max_entries=4)
        geoms = _mtkv_ramp_geometries()
        self.assertEqual(len(geoms), 41)  # 9 warmup + 8 four-tick ramp/steady cycles
        for E, past, T_total in geoms:
            direct = P_max if T_total == T_MAX else emu.project(T_total)
            M = T_total + E - 1
            got = cache.get(E, T_total)
            self.assertTrue(np.array_equal(got, direct[..., :M]), f"projection E={E} past={past}")
        st = cache.stats()
        self.assertEqual(st["hits"], 41)
        self.assertEqual(st["misses"], 0)
        self.assertEqual(st["direct_compute"], 0)
        self.assertLessEqual(st["entries"], 4)

        # Keep the DQL exception explicit: direct T=6/7 projection is not the P_max slice.
        for E, past in ((6, 0), (7, 0)):
            T_total = past + E
            direct = emu.project(T_total)
            unsafe = P_max[..., T_MAX - T_total:T_MAX + T_total - 1]
            self.assertGreater(float(np.max(np.abs(direct - unsafe))), 0.0)
            self.assertIsNone(cache.get(E, T_total))
        self.assertEqual(cache.stats()["direct_compute"], 2)


if __name__ == "__main__":
    unittest.main()
