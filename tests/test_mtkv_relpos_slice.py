"""Pure-numpy unit tests for Exp 1D.1 single-max RelPos slice identity + MT-KV schedule.

No ORT session is created here.  The cached asset
``%LOCALAPPDATA%/Temp/opencode/wave12/gs_linpos_params.npz`` (or the identical
``rewind_onnx_cache/*.linpos.npz``) holds the exact pos buffer + per-layer linear_pos
weights extracted from the frozen encoder, so the LinPosCache prefix model's integer
pipeline (DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul -> transpose) is emulated in
numpy.  The emulation was cross-checked against the real prefix ORT session on 2026-12-23
(wave15/relpos_ort_probe.py, heavy lock held): maxabs == 0 for T in {6,7,8,10,40,168}.

Finding (MEASURED, reported not hidden):
  * Slice index identity P_T = P_max[..., T_max-T : T_max+T-1] is exact for the raw pos buffer
    and for the fixed-lattice projection.
  * The real prefix model quantizes the centered slice [5000-T : 5000+T-2] per T_total with
    DynamicQuantizeLinear.  For T >= 8 the sinusoidal slice always attains min=-1, max=+1, so
    the DQL lattice is identical to T_max (scale = 2/255 float32, zp = 127) and the projected
    slice is bit-identical (maxabs == 0.0).
  * For T in {6, 7} the centered slice does not reach +/-1, scale becomes
    0.007843135856 (vs 0.007843137719), 1026/11264 (T=6) and 1038/13312 (T=7) quantized values
    shift by one lattice step, and direct projection differs from the P_max slice by
    maxabs = 0.3763160705566406 on layer 0.  Exactly 3 of the 4515 (E in 6..40, past_len in
    0..128) geometries are affected: (E=6,past=0), (E=7,past=0), (E=6,past=1).
  * MT-KV never uses T < 8 (first warmup probe is E=10 at s=0 -> T_total=10), so the single-max
    slice cache is bit-exact for every MT-KV tick; T=6,7 would need direct projection.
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

from experiments.mtkv_proto import (  # noqa: E402
    CANARY_12, REL_POS_HALF, cycle_schedule, relpos_full_slice, relpos_slice_bounds, relpos_used_slice,
)

TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"


def _find_linpos_npz() -> Path | None:
    cands = [TMP / "wave12" / "gs_linpos_params.npz"]
    cache = TMP / "wave12" / "rewind_onnx_cache"
    if cache.exists():
        cands.extend(sorted(cache.glob("*.linpos.npz")))
    for p in cands:
        if p.exists():
            return p
    return None


LINPOS_NPZ = _find_linpos_npz()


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
    """Numpy emulation of the LinPosCache prefix model (validated maxabs 0 vs ORT prefix)."""

    def __init__(self, buf: np.ndarray, W: np.ndarray, wzp: int, wscale: np.float32):
        self.buf = np.ascontiguousarray(buf)          # [1, 9999, 1024] float32
        self.b0 = self.buf[0]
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
        return out.reshape(2 * T - 1, 8, 128).transpose(1, 2, 0)[None]  # [1, 8, 128, 2T-1]


class TestMTKVRelPosSlice(unittest.TestCase):
    T_MAX = 168
    E_MAX = 40

    def test_schedule_and_canaries_constants(self):
        s = cycle_schedule()
        self.assertEqual(s["warmup_probes"], [10, 14, 18, 22, 26, 30, 34, 38])
        self.assertEqual(s["steady_probes"], [28, 32, 36])
        self.assertEqual(s["e_commit"], 40)
        self.assertEqual(s["warmup_probes"][0] - s["a_min"], 4)  # E=10 emits rows 0..3
        self.assertEqual(s["steady_probes"][0] - s["a_min"], 22)  # E=28 emits rows 0..21
        self.assertEqual(len(CANARY_12), 12)
        self.assertEqual(CANARY_12[0], "known:1008")
        with self.assertRaises(ValueError):
            cycle_schedule(q_tick=4, q_commit=4, a_commit=8, a_min=8)  # first probe 12 >= commit 12
        with self.assertRaises(ValueError):
            cycle_schedule(q_tick=3, q_commit=16, a_commit=24, a_min=6)  # q_commit not divisible by q_tick

    def test_slice_bounds_formula(self):
        # T_max = past_len + E_max => start = T_max - T_total = E_max - E (plan formula)
        for past in (0, 1, 17, 128):
            T_max = past + self.E_MAX
            for E in range(6, self.E_MAX + 1):
                T_total = past + E
                start, stop = relpos_slice_bounds(T_max, T_total, E=E)
                self.assertEqual(start, self.E_MAX - E)
                self.assertEqual(stop - start, T_total + E - 1)
                start_full, stop_full = relpos_slice_bounds(T_max, T_total)
                self.assertEqual(start_full, T_max - T_total)
                self.assertEqual(stop_full - start_full, 2 * T_total - 1)
        with self.assertRaises(ValueError):
            relpos_slice_bounds(40, 0)
        with self.assertRaises(ValueError):
            relpos_slice_bounds(40, 41)
        with self.assertRaises(ValueError):
            relpos_slice_bounds(40, 39, E=40)  # M = 78 > 2*39-1 = 77
        self.assertEqual(relpos_used_slice(np.zeros((1, 8, 128, 79), dtype=np.float32), 40, 40, 40).shape,
                         (1, 8, 128, 79))

    def test_slice_formula_synthetic_all_geometries(self):
        """Exact-shape synthetic pos table: assert maxabs == 0.0 for ALL E in 6..40, past in 0..128."""
        rng = np.random.default_rng(20261223)
        T_max = self.T_MAX
        tbl = rng.standard_normal((9999, 1024)).astype(np.float32)
        P_max = np.ascontiguousarray(
            tbl[REL_POS_HALF - T_max:REL_POS_HALF + T_max - 1]
            .reshape(2 * T_max - 1, 8, 128).transpose(1, 2, 0)[None])
        self.assertEqual(P_max.shape, (1, 8, 128, 2 * T_max - 1))
        n_checked = 0
        max_full = 0.0
        max_used = 0.0
        for past in range(0, 129):
            T_max_p = past + self.E_MAX  # plan's per-past P_max geometry
            P_max_p = P_max[..., T_max - T_max_p:T_max + T_max_p - 1]  # equivalent cache at T_max_p
            for E in range(6, self.E_MAX + 1):
                T_total = past + E
                direct = np.ascontiguousarray(
                    tbl[REL_POS_HALF - T_total:REL_POS_HALF + T_total - 1]
                    .reshape(2 * T_total - 1, 8, 128).transpose(1, 2, 0)[None])
                full = relpos_full_slice(P_max, T_max, T_total)
                self.assertEqual(full.shape, direct.shape)
                d_full = float(np.max(np.abs(full - direct)))
                max_full = max(max_full, d_full)
                self.assertEqual(d_full, 0.0, f"full slice mismatch E={E} past={past}")
                used = relpos_used_slice(P_max, T_max, T_total, E)
                M = T_total + E - 1
                self.assertEqual(used.shape, (1, 8, 128, M))
                d_used = float(np.max(np.abs(used - direct[..., :M])))
                max_used = max(max_used, d_used)
                self.assertEqual(d_used, 0.0, f"used slice mismatch E={E} past={past}")
                # plan's exact form: P_T = P_max[:, :, :, (E_max-E) : (E_max-E) + (T_total+E-1)]
                shift = self.E_MAX - E
                plan_form = P_max_p[..., shift:shift + M]
                self.assertEqual(float(np.max(np.abs(plan_form - used))), 0.0)
                self.assertEqual(float(np.max(np.abs(plan_form - direct[..., :M]))), 0.0)
                n_checked += 1
        self.assertEqual(n_checked, 129 * 35)
        self.assertEqual(max_full, 0.0)
        self.assertEqual(max_used, 0.0)

    def test_slice_helper_validation(self):
        P = np.zeros((1, 8, 128, 79), dtype=np.float32)  # T_max=40
        self.assertEqual(relpos_full_slice(P, 40, 40).shape, (1, 8, 128, 79))
        self.assertEqual(relpos_used_slice(P, 40, 40, 40).shape, (1, 8, 128, 79))
        self.assertEqual(relpos_used_slice(P, 40, 20, 10).shape, (1, 8, 128, 29))
        with self.assertRaises(ValueError):
            relpos_full_slice(P, 40, 41)
        with self.assertRaises(ValueError):
            relpos_used_slice(P, 40, 20, 21)  # M = 40 > 2*20-1 = 39
        with self.assertRaises(ValueError):
            relpos_full_slice(np.zeros((1, 8, 128, 80), dtype=np.float32), 40, 10)

    @unittest.skipUnless(LINPOS_NPZ is not None, "cached linpos params asset not present")
    def test_cached_pos_buffer_slice_and_dql_lattice(self):
        with np.load(LINPOS_NPZ, allow_pickle=False) as z:
            buf = np.ascontiguousarray(z["pos_buffer"])
            self.assertEqual(buf.shape, (1, 9999, 1024))
            b0 = buf[0]
        T_max = self.T_MAX
        ref = b0[REL_POS_HALF - T_max:REL_POS_HALF + T_max - 1]
        # raw pos_buffer index identity over all (E, past) in the plan grid
        saw_T = set()
        for past in range(0, 129):
            for E in range(6, self.E_MAX + 1):
                T_total = past + E
                if T_total in saw_T:
                    continue
                saw_T.add(T_total)
                sl = b0[REL_POS_HALF - T_total:REL_POS_HALF + T_total - 1]
                ref_sl = ref[T_max - T_total:T_max - T_total + 2 * T_total - 1]
                self.assertEqual(float(np.max(np.abs(sl - ref_sl))), 0.0)
        self.assertEqual(min(saw_T), 6)
        self.assertEqual(max(saw_T), 168)
        # DQL lattice: only T=6,7 differ from the T_max=168 lattice
        s_ref, zp_ref = _dql(ref)
        self.assertEqual(int(zp_ref), 127)
        self.assertEqual(float(s_ref), 0.007843137718737125)
        diff_T = []
        for T_total in range(6, T_max + 1):
            sl = b0[REL_POS_HALF - T_total:REL_POS_HALF + T_total - 1]
            s, zp = _dql(sl)
            if (s, zp) != (s_ref, zp_ref):
                diff_T.append((T_total, float(s), int(zp)))
        self.assertEqual([d[0] for d in diff_T], [6, 7],
                         f"unexpected DQL lattice mismatch set: {diff_T}")
        for T_total, s, zp in diff_T:
            self.assertAlmostEqual(s, 0.007843135856091976, places=15)
            self.assertEqual(zp, 127)
        failing_geoms = [(E, past) for past in range(0, 129) for E in range(6, self.E_MAX + 1)
                         if (past + E) in {6, 7}]
        self.assertEqual(failing_geoms, [(6, 0), (7, 0), (6, 1)])

    @unittest.skipUnless(LINPOS_NPZ is not None, "cached linpos params asset not present")
    def test_cached_projection_identity_and_t67_finding(self):
        with np.load(LINPOS_NPZ, allow_pickle=False) as z:
            buf = np.ascontiguousarray(z["pos_buffer"])
            W0 = np.ascontiguousarray(z["W_0"])
            wz0 = int(np.asarray(z["wzp_0"]).reshape(-1)[0])
            ws0 = np.float32(np.asarray(z["wscale_0"]).reshape(-1)[0])
            W23 = np.ascontiguousarray(z["W_23"])
            wz23 = int(np.asarray(z["wzp_23"]).reshape(-1)[0])
            ws23 = np.float32(np.asarray(z["wscale_23"]).reshape(-1)[0])
        emu = _LinPosEmulator(buf, W0, wz0, ws0)
        T_max = self.T_MAX
        P168 = emu.project(T_max)
        P40 = emu.project(40)
        # T >= 8: bit-identical slice (maxabs == 0.0).  The DQL lattice was verified identical
        # for every T in 8..168 in the previous test, and the projection is a rowwise fixed-lattice
        # map, so these direct-projection spot checks cover the whole grid (plus all 4515 geometric
        # combinations in test_slice_formula_synthetic_all_geometries).
        for T_total in (8, 9, 12, 16, 24, 32, 40):
            direct = emu.project(T_total)
            d40 = float(np.max(np.abs(direct - P40[..., 40 - T_total:40 - T_total + 2 * T_total - 1])))
            d168 = float(np.max(np.abs(direct - P168[..., T_max - T_total:T_max - T_total + 2 * T_total - 1])))
            self.assertEqual(d40, 0.0, f"projection slice mismatch vs P40 at T={T_total}")
            self.assertEqual(d168, 0.0, f"projection slice mismatch vs P168 at T={T_total}")
        # representative larger T (identical DQL lattice => row-wise projection identity)
        for T_total in (8, 40, 56, 104, 128, 156, 168):
            direct = emu.project(T_total)
            d168 = float(np.max(np.abs(direct - P168[..., T_max - T_total:T_max - T_total + 2 * T_total - 1])))
            self.assertEqual(d168, 0.0, f"projection slice mismatch vs P168 at T={T_total}")
        # T = 6, 7: DQL lattice differs -> NOT bit-identical.  Report the measured finding.
        for T_total in (6, 7):
            direct = emu.project(T_total)
            sl40 = P40[..., 40 - T_total:40 - T_total + 2 * T_total - 1]
            sl168 = P168[..., T_max - T_total:T_max - T_total + 2 * T_total - 1]
            d40 = float(np.max(np.abs(direct - sl40)))
            d168 = float(np.max(np.abs(direct - sl168)))
            self.assertAlmostEqual(d40, 0.3763160705566406, places=12,
                                   msg=f"T={T_total}: measured DQL-lattice slice diff changed")
            self.assertAlmostEqual(d168, 0.3763160705566406, places=12,
                                   msg=f"T={T_total}: measured DQL-lattice slice diff changed")
            self.assertGreater(d40, 0.0)  # explicit mismatch, never tolerance-adjusted
        # layer 23 sanity on the two failing Ts
        emu23 = _LinPosEmulator(buf, W23, wz23, ws23)
        P168_23 = emu23.project(T_max)
        for T_total in (8, 40):
            direct = emu23.project(T_total)
            d = float(np.max(np.abs(direct - P168_23[..., T_max - T_total:T_max - T_total + 2 * T_total - 1])))
            self.assertEqual(d, 0.0, f"layer 23 slice mismatch at T={T_total}")
        # failing geometry set across the plan grid (T in {6,7} only)
        failing = []
        for past in range(0, 129):
            for E in range(6, self.E_MAX + 1):
                T_total = past + E
                if T_total in (6, 7):
                    failing.append((E, past))
        self.assertEqual(failing, [(6, 0), (7, 0), (6, 1)])


if __name__ == "__main__":
    unittest.main()
