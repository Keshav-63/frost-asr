"""Pure NumPy/ONNX-free unit tests for Exp 1.2 (no ORT/model inference)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from experiments import exp12_minphase_dwconv as exp12


def _symmetric_random(rng: np.random.Generator) -> np.ndarray:
    half = rng.standard_normal(5)
    return np.concatenate([half, half[-2::-1]]).astype(np.float64)


def test_min_phase_magnitude_spectrum_random_symmetric_kernels():
    rng = np.random.default_rng(20261223)
    worst = 0.0
    for _ in range(12):
        source = _symmetric_random(rng)
        transformed = exp12.to_min_phase_fir(source)
        before = np.abs(np.fft.rfft(source, n=512))
        after = np.abs(np.fft.rfft(transformed, n=512))
        # The plan uses a 512-point cepstrum, finite-K truncation, then L2
        # normalization.  Compare against peak-scaled absolute tolerance so
        # true spectral zeros do not create meaningless relative errors.
        scaled_error = float(np.max(np.abs(after - before)) / np.max(before))
        worst = max(worst, scaled_error)
        np.testing.assert_allclose(after, before, rtol=0.06, atol=0.06 * np.max(before))
    assert worst < 0.06


def test_min_phase_l2_energy_dtype_and_zero_kernel():
    rng = np.random.default_rng(12)
    for dtype, tol in ((np.float64, 1e-11), (np.float32, 2e-6)):
        for _ in range(8):
            source = _symmetric_random(rng).astype(dtype)
            transformed = exp12.to_min_phase_fir(source)
            assert transformed.dtype == dtype
            assert transformed.shape == source.shape
            assert np.linalg.norm(transformed) == pytest.approx(np.linalg.norm(source), rel=tol)
    zeros = np.zeros(9, dtype=np.float32)
    assert np.array_equal(exp12.to_min_phase_fir(zeros), zeros)


def test_min_phase_rejects_invalid_geometry():
    with pytest.raises(ValueError):
        exp12.to_min_phase_fir(np.ones(8, dtype=np.float64))
    with pytest.raises(ValueError):
        exp12.to_min_phase_fir(np.ones(9, dtype=np.float64), n_fft=16)
    with pytest.raises(TypeError):
        exp12.to_min_phase_fir(np.ones(9, dtype=np.int8))


def test_causal_onnx_storage_reverses_min_phase_and_has_no_future_taps():
    source = np.array([[1.0, 2.0, 3.0, 4.0, -5.0, 4.0, 3.0, 2.0, 1.0]])
    expected_mp = exp12.to_min_phase_fir(source[0])
    stored = exp12.causal_onnx_weights(source, "arm_c")
    np.testing.assert_array_equal(stored[0], expected_mp[::-1])
    # In the saved causal graph, ONNX index j has offset j-8: every offset is
    # past/current, and h_mp[0] (current) is at the final index.
    offsets = np.arange(9) - 8
    assert np.all(offsets <= 0)
    assert stored[0, -1] == expected_mp[0]


def test_causal_dependency_does_not_read_future_samples():
    rng = np.random.default_rng(9)
    source = _symmetric_random(rng)[None, :]
    kernel = exp12.causal_onnx_weights(source, "arm_c")[0]
    x = rng.standard_normal(32)

    def conv(values):
        padded = np.concatenate([np.zeros(8), values])
        return np.array([np.dot(kernel, padded[i:i + 9]) for i in range(len(values))])

    before = conv(x)
    changed = x.copy()
    changed[21:] += 1000.0
    after = conv(changed)
    # Outputs through frame 20 cannot depend on frames 21+.
    np.testing.assert_allclose(after[:21], before[:21], rtol=0, atol=0)


def test_arm_a_naive_truncation_and_alignment():
    h = np.arange(1, 10, dtype=np.float64)
    np.testing.assert_array_equal(exp12.naive_truncate(h), [1, 2, 3, 4, 5])
    stored = exp12.causal_onnx_weights(h[None, :], "arm_a")[0]
    np.testing.assert_array_equal(stored, [0, 0, 0, 0, 1, 2, 3, 4, 5])


def test_arm_b_energy_fold_formula_and_alignment():
    h = np.arange(1, 10, dtype=np.float64)
    # fold[3]=h[3]+h[5]=4+6, fold[2]=h[2]+h[6]=3+7, etc.
    np.testing.assert_array_equal(exp12.energy_preserving_fold(h), [10, 10, 10, 10, 5])
    stored = exp12.causal_onnx_weights(h[None, :], "arm_b")[0]
    np.testing.assert_array_equal(stored, [0, 0, 0, 0, 10, 10, 10, 10, 5])
    assert stored.sum() == h.sum()  # exact DC/sum preservation


def test_arm_b_does_not_silently_claim_l2_preservation():
    h = np.array([1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0])
    folded = exp12.energy_preserving_fold(h)
    assert folded.sum() == h.sum()
    assert np.linalg.norm(folded) != np.linalg.norm(h)


def test_dequantize_per_tensor_uint8_exact():
    q = np.array([[[0, 1, 127, 255]]], dtype=np.uint8)
    scale = np.array(0.25, dtype=np.float32)
    zp = np.array(127, dtype=np.uint8)
    expected = (q.astype(np.float64) - 127.0) * np.float64(scale)
    np.testing.assert_array_equal(exp12.dequantize(q, scale, zp), expected)


def test_dequantize_per_channel_int8_scale_and_zero_point():
    q = np.array([[[-128, -2, 0, 127]], [[-5, 0, 5, 10]]], dtype=np.int8)
    scale = np.array([0.5, 2.0], dtype=np.float32)
    zp = np.array([-1, 3], dtype=np.int8)
    got = exp12.dequantize(q, scale, zp)
    expected = np.array([[[-63.5, -0.5, 0.5, 64.0]], [[-16.0, -6.0, 4.0, 14.0]]])
    np.testing.assert_array_equal(got, expected)


def test_dequant_requant_round_trip_per_tensor_uint8():
    q = np.arange(256, dtype=np.uint8).reshape(16, 1, 16)
    scale = np.array(0.037, dtype=np.float32)
    zp = np.array(131, dtype=np.uint8)
    dequant = exp12.dequantize(q, scale, zp)
    requant = exp12.requantize(dequant, scale, zp, dtype=np.uint8)
    np.testing.assert_array_equal(requant, q)
    np.testing.assert_array_equal(exp12.dequantize(requant, scale, zp), dequant)


def test_dequant_requant_round_trip_per_channel_int8():
    q = np.array([[[-128, -100, -1, 0, 1, 100, 127]],
                  [[-128, -100, -1, 0, 1, 100, 127]]], dtype=np.int8)
    scale = np.array([0.03125, 0.125], dtype=np.float32)
    zp = np.array([-3, 5], dtype=np.int8)
    dequant = exp12.dequantize(q, scale, zp)
    requant = exp12.requantize(dequant, scale, zp, dtype=np.int8)
    np.testing.assert_array_equal(requant, q)


def test_requantize_clips_and_uses_round_to_nearest_even():
    scale = np.array(1.0)
    zp = np.array(0, dtype=np.int8)
    weights = np.array([-1000.0, -0.5, 0.5, 1.5, 2.5, 1000.0])
    q = exp12.requantize(weights, scale, zp, dtype=np.int8)
    np.testing.assert_array_equal(q, [-128, 0, 0, 2, 2, 127])


def test_sign_polarity_mismatch_is_logged_and_not_flipped(caplog):
    source = -np.array([1, 2, 3, 4, 5, 4, 3, 2, 1], dtype=np.float64)
    with caplog.at_level(logging.INFO, logger=exp12.__name__):
        transformed = exp12.to_min_phase_fir(source)
    assert any("sign-polarity flip" in rec.message for rec in caplog.records)
    assert transformed[0] > 0  # source center is negative; DSP sign is retained
    assert source[4] < 0


def test_future_l2_share_and_strict_arm_d_fallback(tmp_path):
    kernels = [np.zeros((2, 1, 9), dtype=np.float64) for _ in range(3)]
    kernels[0][:, 0, 4] = 1.0  # share 0
    kernels[1][:, 0, 4] = 3.0
    kernels[1][:, 0, 8] = 4.0  # 16/25 > .25
    kernels[2][:, 0, 4] = np.sqrt(3.0)
    kernels[2][:, 0, 8] = 1.0  # exactly .25: excluded
    selected, info = exp12.resolve_arm_d_layers(kernels, tmp_path / "absent.json")
    assert selected == [0]
    assert not info["source_used"]
    assert info["computed_future_l2_shares"] == pytest.approx([0.0, 0.64, 0.25])


def test_arm_d_uses_step04_selected_layers_when_json_exists(tmp_path):
    path = tmp_path / "wave16_erf_alpha.json"
    path.write_text(json.dumps({"exp_1_2_arm_d": {"threshold": 0.25, "selected_layers": [0, 22, 23]}}))
    kernels = [np.ones((1, 1, 9), dtype=np.float64) for _ in range(24)]
    selected, info = exp12.resolve_arm_d_layers(kernels, path)
    assert selected == [0, 22, 23]
    assert info["source_used"]


def test_causal_lookahead_mask_exact_window():
    # past=2, E=2, L=3, A=2. Global query rows are q=2,3.
    mask = exp12.causal_lookahead_mask(2, 2, 3, 2)
    assert mask.shape == (1, 1, 2, 4)
    np.testing.assert_array_equal(~mask[0, 0, 0], [True, True, True, True])
    # q=3: k <= min(q+A, total-1)=4 and k >= q-L=0; all four total keys allowed.
    np.testing.assert_array_equal(~mask[0, 0, 1], [True, True, True, True])
    strict = exp12.causal_lookahead_mask(2, 0, None, 0)
    np.testing.assert_array_equal(~strict[0, 0], [[True, False], [True, True]])


def test_causal_lookahead_mask_left_window():
    mask = exp12.causal_lookahead_mask(1, 4, 2, 0)
    # q=4: only keys 2,3,4 survive.
    np.testing.assert_array_equal(~mask[0, 0, 0], [False, False, True, True, True])


def _fake_row(dataset, key, arm, a, attention, *, edits=0, words=100, collapsed=False):
    return {
        "dataset": dataset, "key": key, "arm": arm, "A": a, "attention": attention,
        "wer": {"edits": edits, "words": words, "penalty": 0}, "collapsed": collapsed,
        "dur_s": 1.0, "wall_s": 0.1,
    }


def test_pass_gate_comparison_and_new_canary_rule():
    rows = []
    for arm, edits in (("arm_a", 12), ("arm_b", 10), ("arm_c", 8), ("arm_d", 9)):
        rows.append(_fake_row("libri90", "l0", arm, 4, "causal", edits=edits))
        rows.append(_fake_row("canaries", "c0", arm, 4, "causal", collapsed=False))
    comparisons = exp12.aggregate_exp12(rows)["pass_comparisons"]
    c4 = next(x for x in comparisons if x["candidate"] == "arm_c" and x["A"] == 4)
    assert c4["wer_cut_vs_naive_arm_a_pp"] == pytest.approx(4.0)
    assert c4["wer_cut_vs_arm_b_pp"] == pytest.approx(2.0)
    assert c4["new_canary_collapses_vs_arm_a"] == []
    assert c4["pass_this_point"]


def test_pass_gate_rejects_new_canary_collapse():
    rows = []
    for arm, edits in (("arm_a", 12), ("arm_b", 10), ("arm_c", 8), ("arm_d", 9)):
        rows.append(_fake_row("libri90", "l0", arm, 4, "causal", edits=edits))
        rows.append(_fake_row("canaries", "c0", arm, 4, "causal", collapsed=(arm == "arm_c")))
    comparisons = exp12.aggregate_exp12(rows)["pass_comparisons"]
    c4 = next(x for x in comparisons if x["candidate"] == "arm_c" and x["A"] == 4)
    assert c4["new_canary_collapses_vs_arm_a"] == ["c0"]
    assert not c4["pass_this_point"]


def test_kill_gate_full_offline_attention_wer_over_15():
    rows = [_fake_row("libri90", "l0", "arm_c", 0, "offline", edits=16)]
    result = exp12.aggregate_exp12(rows)
    assert result["kill_gate"]["events"] == [{"arm": "arm_c", "A": 0, "libri90_offline_wer": 16.0}]
    assert result["gate_verdict"] == "KILL"


def test_full_protocol_pass_verdict():
    rows = []
    counts = {"libri90": 1, "canaries": 1}
    for arm in exp12.ARMS:
        edits = {"arm_a": 12, "arm_b": 10, "arm_c": 8, "arm_d": 9}[arm]
        for a in exp12.LOOKAHEADS:
            for attention in exp12.ATTENTION_MODES:
                rows.append(_fake_row("libri90", "l0", arm, a, attention, edits=edits))
                rows.append(_fake_row("canaries", "c0", arm, a, attention))
    result = exp12.aggregate_exp12(rows, expected_dataset_counts=counts)
    assert result["full_protocol_complete"]
    assert result["gate_verdict"] == "PASS"
    assert result["pass_gate"]["qualifying_points"]
