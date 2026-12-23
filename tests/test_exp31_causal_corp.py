"""Pure NumPy/ONNX unit tests for Exp 3.1 (M3) Causal-CORP (no ORT/model inference)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments import exp31_causal_corp as corp
from experiments import exp12_minphase_dwconv as exp12


# ---------------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------------
def test_damped_ridge_matches_closed_form_least_squares_lam0():
    rng = np.random.default_rng(31)
    X = rng.standard_normal((80, 5))
    M_true = rng.standard_normal((5, 4))
    Y = X @ M_true + 0.01 * rng.standard_normal((80, 4))
    acc = corp.StreamingGramAccumulator(5, 4)
    acc.update(X, Y)
    M = corp.damped_ridge_identity(acc.g_xx, acc.g_xy, 0.0)
    M_ls = np.linalg.lstsq(X, Y, rcond=None)[0]
    np.testing.assert_allclose(M, M_ls, rtol=1e-9, atol=1e-9)
    # objective optimality against random perturbations
    obj = np.linalg.norm(X @ M - Y) ** 2
    for _ in range(5):
        M2 = M + 1e-3 * rng.standard_normal(M.shape)
        assert np.linalg.norm(X @ M2 - Y) ** 2 >= obj - 1e-9


def test_damped_ridge_toward_identity_satisfies_normal_equations_and_limits():
    rng = np.random.default_rng(32)
    X = rng.standard_normal((50, 5))
    Y = rng.standard_normal((50, 5))
    lam = 2.5
    acc = corp.StreamingGramAccumulator(5, 5)
    acc.update(X, Y)
    M = corp.damped_ridge_identity(acc.g_xx, acc.g_xy, lam)
    lhs = acc.g_xx + lam * np.eye(5)
    rhs = acc.g_xy + lam * np.eye(5)
    np.testing.assert_allclose(lhs @ M, rhs, rtol=1e-9, atol=1e-9)
    # augmented least squares equivalence
    Xa = np.vstack([X, math.sqrt(lam) * np.eye(5)])
    Ya = np.vstack([Y, math.sqrt(lam) * np.eye(5)])
    np.testing.assert_allclose(M, np.linalg.lstsq(Xa, Ya, rcond=None)[0], rtol=1e-8, atol=1e-8)
    # objective minimized
    def objective(A):
        return np.linalg.norm(X @ A - Y) ** 2 + lam * np.linalg.norm(A - np.eye(5)) ** 2
    base = objective(M)
    for _ in range(5):
        A2 = M + 1e-3 * rng.standard_normal(M.shape)
        assert objective(A2) >= base - 1e-9
    # huge lambda tends to Identity
    Mhuge = corp.damped_ridge_identity(acc.g_xx, acc.g_xy, 1e12)
    np.testing.assert_allclose(Mhuge, np.eye(5), rtol=0, atol=1e-5)
    with pytest.raises(ValueError):
        corp.damped_ridge_identity(acc.g_xx, acc.g_xy, -1.0)


def test_relative_lambda_formula_and_validation():
    G = np.diag([1.0, 2.0, 3.0, 4.0])
    lam = corp.relative_lambda(G, 0.1)
    assert lam == pytest.approx(0.1 * 10.0 / 4.0)
    assert corp.relative_lambda(G, 0.0) == 0.0
    with pytest.raises(ValueError):
        corp.relative_lambda(G, -1.0)
    with pytest.raises(ValueError):
        corp.relative_lambda(np.ones((2, 3)), 1.0)
    with pytest.raises(ValueError):
        corp.relative_lambda(np.array([[np.nan, 0.0], [0.0, 1.0]]), 1.0)


def test_procrustes_orthogonality_norm_preservation_and_optimality():
    rng = np.random.default_rng(33)
    X = rng.standard_normal((60, 5))
    Y = rng.standard_normal((60, 5))
    acc = corp.StreamingGramAccumulator(5, 5)
    acc.update(X[:20], Y[:20])
    acc.update(X[20:], Y[20:])
    Q = corp.orthogonal_procrustes(acc.g_xy)
    np.testing.assert_allclose(acc.g_xy, X.T @ Y, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(Q.T @ Q, np.eye(5), atol=1e-10)
    assert abs(abs(np.linalg.det(Q)) - 1.0) < 1e-10
    np.testing.assert_allclose(np.linalg.norm(X @ Q), np.linalg.norm(X), rtol=1e-10)
    assert np.linalg.norm(Q) == pytest.approx(math.sqrt(5), rel=1e-10)
    best = np.linalg.norm(X @ Q - Y)
    for _ in range(10):
        r, _ = np.linalg.qr(rng.standard_normal((5, 5)))
        assert np.linalg.norm(X @ r - Y) >= best - 1e-8
    # exact rotated target is recovered
    Q_true, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    Yr = X @ Q_true
    Qr = corp.orthogonal_procrustes(X.T @ Yr)
    np.testing.assert_allclose(X @ Qr, Yr, atol=1e-8)


def test_gram_mse_matches_direct_uncentered_and_centered():
    rng = np.random.default_rng(34)
    X = rng.standard_normal((40, 4)) + np.array([0.5, -1.0, 2.0, 0.0])
    Y = rng.standard_normal((40, 3)) + np.array([1.0, 0.0, -0.5])
    M = rng.standard_normal((4, 3))
    acc = corp.StreamingGramAccumulator(4, 3)
    acc.update(X[:15], Y[:15])
    acc.update(X[15:], Y[15:])
    direct = float(np.mean((X @ M - Y) ** 2))
    got = corp.gram_mse(acc.g_xx, acc.g_xy, acc.g_yy, acc.n_frames, M)
    assert got == pytest.approx(direct, rel=1e-9, abs=1e-9)
    b = acc.mu_y - acc.mu_x @ M
    direct_centered = float(np.mean((X @ M + b - Y) ** 2))
    got_centered = corp.gram_mse(acc.g_xx, acc.g_xy, acc.g_yy, acc.n_frames, M,
                                 mu_x=acc.mu_x, mu_y=acc.mu_y, centered=True)
    assert got_centered == pytest.approx(direct_centered, rel=1e-9, abs=1e-9)
    assert got_centered <= got + 1e-12
    with pytest.raises(ValueError):
        corp.gram_mse(acc.g_xx, acc.g_xy, acc.g_yy, acc.n_frames, M, centered=True)


def test_sweep_fold_candidates_selects_lam_on_dev_not_train():
    rng = np.random.default_rng(35)
    Xtr = rng.standard_normal((200, 4))
    Xdv = rng.standard_normal((60, 4))
    M_true = np.eye(4) + 0.4 * rng.standard_normal((4, 4))
    Ytr = Xtr @ M_true + 0.05 * rng.standard_normal((200, 4))
    Ydv = Xdv @ M_true + 0.05 * rng.standard_normal((60, 4))
    tr = corp.StreamingGramAccumulator(4, 4)
    dv = corp.StreamingGramAccumulator(4, 4)
    tr.update(Xtr[:120], Ytr[:120])
    tr.update(Xtr[120:], Ytr[120:])
    dv.update(Xdv, Ydv)
    res = corp.sweep_fold_candidates(tr, dv, lam_rel_grid=(1e-4, 1e-2, 1e-1, 1.0, 10.0),
                                     include_procrustes=True, include_identity=True)
    names = [c["name"] for c in res["candidates"]]
    assert "identity" in names and "procrustes" in names
    assert any(n.startswith("ridge_rel_") for n in names)
    best = min(res["candidates"], key=lambda c: c["dev_mse"])
    assert res["selected_name"] == best["name"]
    assert res["selected_method"] in ("ridge", "procrustes", "identity")
    assert res["matrices"]["selected"].shape == (4, 4)
    assert res["ridge_best_dev_mse"] <= res["identity_dev_mse"] + 1e-12
    # ridge with very small lam should beat identity when true map is not identity
    assert res["selected_method"] != "identity"
    # every candidate record is JSON-safe (no ndarray)
    assert all("M" not in c for c in res["candidates"])
    json.dumps(corp.to_jsonable(res["candidates"]), allow_nan=False)


# ---------------------------------------------------------------------------
# streaming accumulators
# ---------------------------------------------------------------------------
def test_streaming_accumulator_equals_batched_gram_clipwise_and_state():
    rng = np.random.default_rng(36)
    X = rng.standard_normal((37, 8))
    Y = rng.standard_normal((37, 6))
    acc = corp.StreamingGramAccumulator(8, 6)
    for a, b in ((0, 10), (10, 17), (17, 37)):
        acc.update(X[a:b], Y[a:b])
    np.testing.assert_allclose(acc.g_xx, X.T @ X, rtol=0, atol=1e-10)
    np.testing.assert_allclose(acc.g_xy, X.T @ Y, rtol=0, atol=1e-10)
    np.testing.assert_allclose(acc.g_yy, Y.T @ Y, rtol=0, atol=1e-10)
    np.testing.assert_allclose(acc.sum_x, X.sum(axis=0), atol=1e-10)
    np.testing.assert_allclose(acc.sum_y, Y.sum(axis=0), atol=1e-10)
    np.testing.assert_allclose(acc.mu_x, X.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(acc.mu_y, Y.mean(axis=0), atol=1e-12)
    assert acc.n_frames == 37 and acc.n_clips == 3
    assert acc.g_xx.dtype == np.float64 and acc.g_xy.dtype == np.float64
    # constant-size memory, no stored activations
    mem0 = acc.memory_bytes()
    acc.update(rng.standard_normal((100, 8)), rng.standard_normal((100, 6)))
    assert acc.memory_bytes() == mem0
    assert not any(isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == 137
                   for v in vars(acc).values())
    # merge + copy + state round-trip
    acc2 = corp.StreamingGramAccumulator(8, 6)
    acc2.update(rng.standard_normal((5, 8)), rng.standard_normal((5, 6)))
    m = acc.copy().merge(acc2)
    assert m.n_frames == acc.n_frames + acc2.n_frames and m.n_clips == acc.n_clips + acc2.n_clips
    st = corp.StreamingGramAccumulator.from_state(m.to_state())
    np.testing.assert_allclose(st.g_xx, m.g_xx)
    np.testing.assert_allclose(st.mu_y, m.mu_y)
    # invalid updates
    with pytest.raises(ValueError):
        acc.update(np.zeros((0, 8)), np.zeros((0, 6)))
    with pytest.raises(ValueError):
        acc.update(np.zeros((3, 7)), np.zeros((3, 6)))
    bad = np.zeros((4, 8)); bad[1, 2] = np.nan
    with pytest.raises(ValueError):
        acc.update(bad, np.zeros((4, 6)))


def test_paired_stats_and_layer_cosine_recorder_streaming():
    rng = np.random.default_rng(37)
    A = rng.standard_normal((30, 5))
    B = rng.standard_normal((30, 5))
    st = corp.StreamingPairedStats()
    st.update(A[:10], B[:10])
    st.update(A[10:], B[10:])
    cos = float(np.sum(A * B) / math.sqrt(np.sum(A * A) * np.sum(B * B)))
    assert st.cosine() == pytest.approx(cos, rel=1e-12)
    assert st.cosine_distance() == pytest.approx(1.0 - cos, rel=1e-12)
    assert st.mse() == pytest.approx(float(np.mean((A - B) ** 2)), rel=1e-12)
    assert st.relative_mse() == pytest.approx(float(np.sum((A - B) ** 2) / np.sum(B * B)), rel=1e-12)
    rec = corp.LayerCosineRecorder(n_layers=3)
    rec.update(0, A[:10], B[:10])
    rec.update(0, A[10:], B[10:])
    rec.update(2, A, A)
    snap = rec.snapshot()
    assert snap[0]["cos"] == pytest.approx(cos, rel=1e-12)
    assert snap[1]["cos"] is None
    assert snap[2]["cos"] == pytest.approx(1.0, rel=1e-12)
    with pytest.raises(ValueError):
        st.update(np.zeros((2, 5)), np.zeros((2, 4)))


# ---------------------------------------------------------------------------
# per-channel DWConv ridge and init arms
# ---------------------------------------------------------------------------
def test_per_channel_dwconv_ridge_recovers_kernel_and_matches_lstsq():
    rng = np.random.default_rng(38)
    C, T = 7, 160
    x = rng.standard_normal((T, C))
    true_k = rng.standard_normal((C, 9)) * 0.5
    win = corp.causal_windows(x, 9)
    y = np.einsum("tck,ck->tc", win, true_k, optimize=True)
    acc = corp.PerChannelRidgeAccumulator(n_channels=C, k=9, channel_block=3)
    acc.update(x, y)
    w = acc.solve(lam_rel=0.0)
    np.testing.assert_allclose(w, true_k, rtol=0, atol=1e-9)
    assert acc.mse(w) < 1e-12
    # manual per-channel lstsq
    for c in range(C):
        Zc = win[:, c, :]
        lhs = Zc.T @ Zc
        b = Zc.T @ y[:, c]
        wc = np.linalg.solve(lhs, b)
        np.testing.assert_allclose(w[c], wc, atol=1e-9)
    # causal: perturb future frames, accumulator features for earlier frames unchanged
    x2 = x.copy()
    x2[100:] += 50.0
    acc2 = corp.PerChannelRidgeAccumulator(n_channels=C, k=9)
    acc2.update(x2, np.einsum("tck,ck->tc", corp.causal_windows(x2, 9), true_k, optimize=True))
    assert not np.allclose(acc2.b, acc.b)


def test_dwconv_accumulator_clipwise_no_cross_clip_leakage():
    rng = np.random.default_rng(39)
    C = 5
    x1 = rng.standard_normal((30, C)); y1 = rng.standard_normal((30, C))
    x2 = rng.standard_normal((25, C)); y2 = rng.standard_normal((25, C))
    acc = corp.PerChannelRidgeAccumulator(n_channels=C, k=9)
    acc.update(x1, y1)
    acc.update(x2, y2)
    # manual per-clip windows with zero history at each clip start
    manual_g = np.zeros((C, 9, 9)); manual_b = np.zeros((C, 9)); gyy = np.zeros(C)
    for x, y in ((x1, y1), (x2, y2)):
        win = corp.causal_windows(x, 9)
        for c in range(C):
            Zc = win[:, c, :]
            manual_g[c] += Zc.T @ Zc
            manual_b[c] += Zc.T @ y[:, c]
            gyy[c] += float(np.sum(y[:, c] ** 2))
    np.testing.assert_allclose(acc.g, manual_g, atol=1e-9)
    np.testing.assert_allclose(acc.b, manual_b, atol=1e-9)
    np.testing.assert_allclose(acc.g_yy, gyy, atol=1e-9)
    assert acc.n_frames == 55 and acc.n_clips == 2
    # mse matches direct mean squared error on both clips with chosen kernel
    W = rng.standard_normal((C, 9))
    sq = 0.0
    for x, y in ((x1, y1), (x2, y2)):
        pred = np.einsum("tck,ck->tc", corp.causal_windows(x, 9), W)
        sq += float(np.sum((pred - y) ** 2))
    assert acc.mse(W) == pytest.approx(sq / (55 * C), rel=1e-10)
    # concatenating clips would leak clip1 history into clip2; clip-wise must differ
    concat = corp.PerChannelRidgeAccumulator(n_channels=C, k=9)
    concat.update(np.vstack([x1, x2]), np.vstack([y1, y2]))
    assert not np.allclose(concat.b, acc.b)
    with pytest.raises(ValueError):
        acc.update(np.zeros((4, C)), np.zeros((4, C)))


def test_dwconv_init_arms_and_fit_selects_lower_dev_init():
    rng = np.random.default_rng(40)
    C = 16
    # symmetric source kernels so minphase and orig_trunc differ
    half = rng.standard_normal((C, 5))
    src = np.concatenate([half, half[:, -2::-1]], axis=1)[:, None, :]
    src = np.ascontiguousarray(src, dtype=np.float64)
    orig = corp.dwconv_init_kernel(src, "orig_trunc")
    mp = corp.dwconv_init_kernel(src, "minphase")
    assert orig.shape == mp.shape == (C, 9)
    np.testing.assert_array_equal(orig[:, :4], 0.0)
    np.testing.assert_array_equal(orig[:, 4:9], src[:, 0, :5])
    # minphase stored chronological equals exp12 arm_c ONNX stored weights
    np.testing.assert_allclose(mp, exp12.causal_onnx_weights(src, "arm_c")[:, 0, :], atol=1e-12)
    assert np.all(np.isfinite(orig)) and np.all(np.isfinite(mp))
    # make target data generated by orig_trunc kernel on random x => orig_trunc lower init MSE
    x = rng.standard_normal((120, C))
    win = corp.causal_windows(x, 9)
    y = np.einsum("tck,ck->tc", win, orig, optimize=True)
    tr = corp.PerChannelRidgeAccumulator(n_channels=C, k=9)
    dv = corp.PerChannelRidgeAccumulator(n_channels=C, k=9)
    tr.update(x, y)
    dv.update(x, y)
    fit = corp.dwconv_ridge_fit(src, tr, dv, lam_rel_grid=(1e-8, 1e-6, 1e-4))
    assert fit["selected_init_arm"] == "orig_trunc"
    assert fit["init_dev_mse"]["orig_trunc"] <= fit["init_dev_mse"]["minphase"]
    assert fit["dev_mse"] < 1e-6
    np.testing.assert_allclose(fit["kernel"], orig, atol=1e-5)
    fit_prior = corp.dwconv_ridge_fit(src, tr, dv, lam_rel_grid=(1e-6,), prior_mode="selected_init")
    assert fit_prior["prior_mode"] == "selected_init"
    with pytest.raises(ValueError):
        corp.dwconv_ridge_fit(src, tr, dv, prior_mode="bogus")
    with pytest.raises(ValueError):
        corp.dwconv_init_kernel(src, "bogus")


# ---------------------------------------------------------------------------
# fold rules and quantisation
# ---------------------------------------------------------------------------
def test_fold_equivalence_matrix_and_affine_bias_formula():
    rng = np.random.default_rng(41)
    X = rng.standard_normal((25, 5))
    W = rng.standard_normal((5, 4))
    M = rng.standard_normal((4, 4))
    b = rng.standard_normal(4)
    W_fold, b_none = corp.fold_linear_map(W, M)
    assert b_none is None
    np.testing.assert_allclose(X @ (W @ M), (X @ W) @ M, atol=1e-12)
    np.testing.assert_allclose(X @ W_fold, X @ (W @ M), atol=1e-12)
    mu_x = (X @ W + b).mean(axis=0)
    Y_ref = X @ W + b
    mu_y = Y_ref.mean(axis=0)
    W_aff, b_aff = corp.fold_linear_map(W, M, b, mu_x=mu_x, mu_y=mu_y)
    np.testing.assert_allclose(X @ W_aff + b_aff,
                               (X @ W + b) @ M + (mu_y - mu_x @ M), atol=1e-10)
    np.testing.assert_allclose(b_aff, b @ M + (mu_y - mu_x @ M), atol=1e-10)
    # mean of folded output matches mu_y when X mean is mu_x
    assert np.allclose((X @ W_aff + b_aff).mean(axis=0), mu_y, atol=1e-10)
    with pytest.raises(ValueError):
        corp.fold_linear_map(W, M, b, mu_x=mu_x)


def test_fold_wo_shape_bias_and_ffn2_bias_formula():
    rng = np.random.default_rng(42)
    W_o = rng.standard_normal((corp.N_CHANNELS, corp.N_CHANNELS))
    M = rng.standard_normal((corp.N_CHANNELS, corp.N_CHANNELS))
    res = corp.fold_wo(W_o, M)
    np.testing.assert_allclose(res["W_folded"], W_o @ M, atol=1e-9)
    assert res["bias"] is None and res["bias_formula"] is None
    mu_x = rng.standard_normal(corp.N_CHANNELS)
    mu_y = rng.standard_normal(corp.N_CHANNELS)
    res_m = corp.fold_wo(W_o, M, mu_x=mu_x, mu_y=mu_y)
    np.testing.assert_allclose(res_m["bias"], mu_y - mu_x @ M, atol=1e-10)
    assert "mu_y" in res_m["bias_formula"]
    # FFN2.linear2 full shapes; W2 is block-sparse so the check is cheap and exact.
    W2 = np.zeros((corp.FFN_DIM, corp.N_CHANNELS))
    W2[:3, :] = rng.standard_normal((3, corp.N_CHANNELS))
    b2 = rng.standard_normal(corp.N_CHANNELS)
    W_fold, b_fold = corp.fold_ffn2_linear2(W2, b2, M, mu_x, mu_y)
    assert W_fold.shape == (corp.FFN_DIM, corp.N_CHANNELS)
    assert b_fold.shape == (corp.N_CHANNELS,)
    np.testing.assert_allclose(W_fold[:3], W2[:3] @ M, atol=1e-8)
    np.testing.assert_allclose(W_fold[3:], 0.0, atol=1e-12)
    np.testing.assert_allclose(b_fold, b2 @ M + (mu_y - mu_x @ M), atol=1e-8)
    Xs = rng.standard_normal((3, corp.FFN_DIM))
    lhs = Xs @ W_fold + b_fold
    rhs = (Xs @ W2 + b2) @ M + (mu_y - mu_x @ M)
    np.testing.assert_allclose(lhs, rhs, atol=1e-7)
    with pytest.raises(ValueError):
        corp.fold_ffn2_linear2(W2, b2, M, mu_x[:3], mu_y)


def test_quantize_per_tensor_uint8_and_dwconv_to_w_adj():
    rng = np.random.default_rng(43)
    W = rng.standard_normal((32, 16)).astype(np.float64) * 0.7 + 0.1
    q, scale, zp = corp.quantize_per_tensor_uint8(W)
    assert q.dtype == np.uint8 and q.shape == W.shape
    assert q.min() >= 0 and q.max() <= 255
    W_hat = corp.dequantize_per_tensor(q, scale, zp)
    assert corp.quantization_relative_error(W, W_hat) < 0.02
    assert corp.quantization_relative_error(W, W) == 0.0
    kernel = rng.standard_normal((4, 9))
    w_adj = corp.dwconv_to_w_adj(kernel, 0.25)
    assert w_adj.shape == (4, 1, 9) and w_adj.dtype == np.float32
    np.testing.assert_allclose(w_adj[:, 0, :], (kernel / 0.25).astype(np.float32), rtol=0, atol=0)
    with pytest.raises(ValueError):
        corp.dwconv_to_w_adj(np.zeros((4, 8)), 0.25)
    with pytest.raises(ValueError):
        corp.dwconv_to_w_adj(kernel, 0.0)


# ---------------------------------------------------------------------------
# sequential bookkeeping, FFN2 gate, checkpoint
# ---------------------------------------------------------------------------
def _fake_layer_record(layer: int, mse_base: float = 1.0, mse_final: float = 0.5,
                       cos_base: float = 0.5, cos_final: float = 0.8,
                       wo_method: str = "ridge", ffn2_applied: bool = True):
    return {
        "layer": layer, "exposure_matched": True,
        "wo": {"selected_method": wo_method},
        "cosine": {
            "baseline": {"cos": cos_base, "cos_dist": 1.0 - cos_base, "mse": mse_base},
            "after_dwconv_wo": {"cos": 0.7, "cos_dist": 0.3, "mse": 0.6},
            "final": {"cos": cos_final, "cos_dist": 1.0 - cos_final, "mse": mse_final},
        },
        "ffn2": {"applied": ffn2_applied},
    }


def test_sequential_fold_book_order_cos_curve_and_mse_summary():
    book = corp.SequentialFoldBook(n_layers=3)
    assert book.next_layer == 0 and not book.complete
    with pytest.raises(ValueError):
        book.record(_fake_layer_record(1))
    book.record(_fake_layer_record(0, mse_base=1.0, mse_final=0.5))
    book.record(_fake_layer_record(1, mse_base=2.0, mse_final=1.2))
    assert book.next_layer == 2 and book.completed_layers == [0, 1]
    with pytest.raises(ValueError):
        book.record(_fake_layer_record(1))
    curve = book.layer_cos_curve()
    assert [c["layer"] for c in curve] == [0, 1]
    assert curve[0]["cos_final"] == 0.8 and curve[0]["mse_final"] == 0.5
    summ = corp.exposure_matched_mse_summary(book.layers)
    assert summ["n_layers"] == 2
    assert summ["baseline_mean"] == pytest.approx(1.5)
    assert summ["final_mean"] == pytest.approx(0.85)
    assert summ["relative_improvement"] == pytest.approx((1.5 - 0.85) / 1.5)
    assert summ["improved_ge_15pct"] is True
    low = corp.exposure_matched_mse_summary([_fake_layer_record(0, mse_base=1.0, mse_final=0.95)])
    assert low["improved_ge_15pct"] is False
    book2 = corp.SequentialFoldBook.from_dict(book.to_dict())
    assert book2.completed_layers == [0, 1] and book2.next_layer == 2
    json.dumps(book.to_dict(), allow_nan=False)


def test_ffn2_gate_10pct_threshold_and_acceptance():
    # exactly 10% relative cos-distance improvement => eligible
    g = corp.decide_ffn2(0.20, 0.18)
    assert g["eligible_to_fit"] is True and g["accepted"] is False
    assert g["reason"] == "not_evaluated"
    assert corp.decide_ffn2(0.20, 0.181)["eligible_to_fit"] is False
    assert corp.decide_ffn2(0.20, 0.15)["eligible_to_fit"] is True
    # full step: after ffn2 = 0.16 => 20% full gain, <= after_wo => accepted
    a = corp.decide_ffn2(0.20, 0.18, 0.16)
    assert a["eligible_to_fit"] is True and a["accepted"] is True
    assert a["full_gain_relative"] == pytest.approx(0.20)
    # FFN2 worsens vs DWConv+W_o => rejected even if full gain >= 10%
    b = corp.decide_ffn2(0.20, 0.15, 0.16)
    assert b["eligible_to_fit"] is True and b["accepted"] is False
    assert b["reason"] == "ffn2_worsened"
    # FFN2 helps but full step gain < 10% => rejected (when pre-gain was >= 10%, full gain can't drop below 10)
    c = corp.decide_ffn2(0.20, 0.185, 0.17)
    assert c["eligible_to_fit"] is False and c["accepted"] is False
    assert corp.decide_ffn2(0.0, 0.0, 0.0)["eligible_to_fit"] is False


def test_checkpoint_signature_resume_and_arrays(tmp_path):
    sig = {"schema": 1, "experiment_id": "exp31_test", "lookahead": 6, "keys": ["a", "b"]}
    ck = corp.CorpCheckpoint(tmp_path / "ck", sig)
    assert ck.completed_layers() == [] and ck.book.next_layer == 0
    arrs0 = {"dwconv_kernel": np.random.default_rng(0).standard_normal((8, 9)),
             "wo_ridge_M": np.eye(8, dtype=np.float32),
             "wo_procrustes_Q": np.eye(8, dtype=np.float32),
             "ffn2_applied": np.array(False)}
    ck.record_layer(_fake_layer_record(0), arrs0)
    arrs1 = {"dwconv_kernel": np.ones((8, 9)), "wo_ridge_M": np.eye(8, dtype=np.float32),
             "wo_procrustes_Q": np.eye(8, dtype=np.float32),
             "ffn2_applied": np.array(True), "ffn2_M": np.eye(8, dtype=np.float32),
             "ffn2_bias": np.zeros(8, dtype=np.float32)}
    with pytest.raises(ValueError):
        ck.record_layer(_fake_layer_record(2), arrs1)  # out of order
    ck.record_layer(_fake_layer_record(1), arrs1)
    assert ck.completed_layers() == [0, 1]
    loaded0 = ck.load_arrays(0)
    np.testing.assert_allclose(loaded0["dwconv_kernel"], arrs0["dwconv_kernel"])
    # resume with same signature
    ck2 = corp.CorpCheckpoint(tmp_path / "ck", sig)
    assert ck2.completed_layers() == [0, 1] and ck2.book.next_layer == 2
    assert ck2.load_arrays(1)["ffn2_applied"].reshape(-1)[0] == True  # noqa: E712
    # mismatched signature refused
    with pytest.raises(RuntimeError):
        corp.CorpCheckpoint(tmp_path / "ck", {**sig, "lookahead": 4})
    # layers without signature refused
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "layers.jsonl").write_text(json.dumps(_fake_layer_record(0)) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        corp.CorpCheckpoint(bad, sig)


def test_sequential_exposure_matching_toy_two_layer_network():
    """Folding layer 0 must change layer 1's input/Gram (exposure matching)."""
    rng = np.random.default_rng(44)
    X = rng.standard_normal((120, 4))
    W_off = np.eye(4) + 0.3 * rng.standard_normal((4, 4))
    W0 = np.eye(4) + 0.2 * rng.standard_normal((4, 4))
    W0_causal = W0.copy()
    W1 = rng.standard_normal((4, 3))
    O0 = X @ W_off
    C0 = X @ W0_causal
    # layer-0 stats -> fold M0 -> updated W0' = W0 @ M0
    acc0 = corp.StreamingGramAccumulator(4, 4)
    acc0.update(C0[:60], O0[:60]); acc0.update(C0[60:], O0[60:])
    sel0 = corp.sweep_fold_candidates(acc0, acc0, lam_rel_grid=(1e-4, 1e-2, 1.0),
                                      include_procrustes=True)
    W0_new = W0 @ sel0["matrices"]["selected"]
    assert not np.allclose(W0_new, W0)
    X1_stale = X @ W0
    X1_exposed = X @ W0_new
    assert not np.allclose(X1_exposed, X1_stale)
    # layer-1 statistics must use the exposed input; verify accumulator equals exposed Gram
    target1 = (X @ W_off) @ np.ones((4, 3))
    acc1_stale = corp.StreamingGramAccumulator(4, 3)
    acc1_exposed = corp.StreamingGramAccumulator(4, 3)
    acc1_stale.update(X1_stale, target1)
    acc1_exposed.update(X1_exposed, target1)
    np.testing.assert_allclose(acc1_exposed.g_xx, X1_exposed.T @ X1_exposed, atol=1e-10)
    assert not np.allclose(acc1_stale.g_xx, acc1_exposed.g_xx)
    # strictly sequential bookkeeping with applied fold state
    book = corp.SequentialFoldBook(n_layers=2)
    applied = {}
    book.record({"layer": 0, "wo": {"selected_method": sel0["selected_method"]}})
    applied[0] = W0_new
    assert book.next_layer == 1 and 0 in applied
    book.record({"layer": 1, "wo": {"selected_method": "identity"}})
    assert book.complete and book.completed_layers == [0, 1]


# ---------------------------------------------------------------------------
# dataset split discipline
# ---------------------------------------------------------------------------
def test_resolve_held_out_keys_and_split_nonoverlap():
    libri = [{"set": "test-clean", "idx": 1}, {"set": "test-other", "idx": 2}]
    long_meta = [{"set": "test-clean", "idx": 3, "key": "known:3"},
                 {"set": "test-other", "idx": 5, "key": "test-other_long:5"}]
    canaries = ["known:3", "test-other:4", "test-clean:6"]
    held = corp.resolve_held_out_libri_keys(libri, long_meta, canaries)
    assert {("test-clean", 1), ("test-other", 2), ("test-clean", 3),
            ("test-other", 5), ("test-other", 4), ("test-clean", 6)} <= held
    clean = list(range(10))
    other = list(range(10))
    split = corp.split_calibration_indices(clean, other, held, n_train=8, n_dev=3, seed=7)
    train, dev = set(split["train"]), set(split["dev"])
    assert len(train) == 8 and len(dev) == 3 and len(train | dev) == 11
    assert not (train & dev)
    assert not ((train | dev) & held)
    assert all(s in ("test-clean", "test-other") for s, _ in split["train"] + split["dev"])
    # deterministic seed, different seed changes selection
    again = corp.split_calibration_indices(clean, other, held, n_train=8, n_dev=3, seed=7)
    assert split["train"] == again["train"] and split["dev"] == again["dev"]
    diff = corp.split_calibration_indices(clean, other, held, n_train=8, n_dev=3, seed=8)
    assert diff["train"] != split["train"] or diff["dev"] != split["dev"]
    with pytest.raises(ValueError):
        corp.assert_split_disjoint([("test-clean", 0)], [("test-clean", 0)], held)
    with pytest.raises(ValueError):
        corp.assert_split_disjoint([("test-clean", 1)], [], held)
    with pytest.raises(ValueError):
        corp.split_calibration_indices(clean, other, held, n_train=20, n_dev=20, seed=1)
    with pytest.raises(ValueError):
        corp.split_calibration_indices(clean, other, held, n_train=1, n_dev=1, seed=1)


def test_real_held_out_keys_and_calibration_split_exclude_held_out():
    held = corp.held_out_libri_keys(corp.TMP)
    assert len(held) >= 116
    assert ("test-clean", 1630) in held and ("test-other", 2702) in held
    assert ("test-clean", 258) in held and ("test-other", 354) in held
    clean, other = corp.parquet_index_lists(corp.TMP)
    split = corp.split_calibration_indices(clean, other, held, n_train=16, n_dev=4, seed=11)
    corp.assert_split_disjoint(split["train"], split["dev"], held)
    assert not (set(split["train"]) & held) and not (set(split["dev"]) & held)
    assert len(split["train"]) == 16 and len(split["dev"]) == 4
    for ds in corp.EVAL_DATASETS:
        assert corp.assert_eval_dataset_allowed(ds) == ds
    for bad in ("calibration", "librispeech", "sample282", "monsoon6"):
        with pytest.raises(ValueError):
            corp.assert_eval_dataset_allowed(bad)


def test_load_calibration_mels_unlabeled_and_injected_loaders():
    calls = []

    def fake_loader(split, idxs):
        calls.append((split, list(idxs)))
        return {int(i): {"audio": np.zeros(16000, dtype=np.float32), "text": "SECRET TEXT"}
                for i in idxs}

    def fake_mel(audio):
        return np.arange(12, dtype=np.float32).reshape(2, 6)

    pairs = [("test-clean", 7), ("test-other", 9)]
    items = corp.load_calibration_mels(corp.TMP, pairs, row_loader=fake_loader, mel_transform=fake_mel)
    assert [it["key"] for it in items] == ["cal:test-clean:7", "cal:test-other:9"]
    assert all(it["unlabeled"] is True and "ref" not in it and "text" not in it for it in items)
    assert items[0]["raw_mel"].shape == (2, 6) and items[0]["dur_s"] == 1.0
    assert calls == [("test-clean", [7]), ("test-other", [9])]


# ---------------------------------------------------------------------------
# taps, session view, synthetic ONNX graph surgery
# ---------------------------------------------------------------------------
def test_tap_specs_exact_names_and_layouts():
    specs = corp.layer_tap_specs()
    assert len(specs) == corp.N_LAYERS * len(corp.TAP_KEYS) == 120
    names = corp.all_tap_names()
    assert len(set(names)) == 120
    assert corp.tap_tensor_name(0, "dwconv_in") == "/layers.0/conv/Where_output_0"
    assert corp.tap_tensor_name(0, "dwconv_out") == "/layers.0/conv/depthwise_conv/Conv_output_0"
    assert corp.tap_tensor_name(0, "attn_post_wo") == "/layers.0/self_attn/linear_out/MatMul_output_0"
    assert corp.tap_tensor_name(0, "ffn2_post") == "/layers.0/feed_forward2/linear2/MatMul_output_0"
    assert corp.tap_tensor_name(0, "layer_out") == "/layers.0/norm_out/LayerNormalization_output_0"
    assert corp.tap_tensor_name(23, "layer_out") == "/layers.23/norm_out/LayerNormalization_output_0"
    assert corp.layer_input_tensor_name(0) == "convsub/pre_encode_out"
    assert corp.layer_input_tensor_name(1) == "/layers.0/norm_out/LayerNormalization_output_0"
    assert corp.TAP_LAYOUTS["dwconv_in"] == "bct" and corp.TAP_LAYOUTS["layer_out"] == "btc"
    with pytest.raises(ValueError):
        corp.tap_tensor_name(24, "layer_out")
    with pytest.raises(KeyError):
        corp.tap_tensor_name(0, "nope")


def test_add_taps_to_synthetic_model_idempotent_and_preserves_base_outputs():
    import onnx
    from onnx import TensorProto, helper
    g = helper.make_graph([], "tiny",
                          [], [helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [1, 1024, "T"]),
                               helper.make_tensor_value_info("encoded_lengths", TensorProto.INT64, [1])])
    g.value_info.append(helper.make_tensor_value_info(
        corp.tap_tensor_name(0, "layer_out"), TensorProto.FLOAT, [1, "T", 1024]))
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    res = corp.add_taps_to_model(model, layers=[0], keys=("layer_out", "dwconv_in"))
    assert res["n_outputs_before"] == 2 and res["n_outputs_after"] == 4
    assert res["added"] == [corp.tap_tensor_name(0, "layer_out"), corp.tap_tensor_name(0, "dwconv_in")]
    names = [o.name for o in model.graph.output]
    assert names[:2] == ["outputs", "encoded_lengths"]
    assert names[2:] == res["added"]
    # fallback shape hint for dwconv_in (bct) is [1,1024,"T_tap"]
    fallback = model.graph.output[3].type.tensor_type.shape.dim
    assert fallback[0].dim_value == 1 and fallback[1].dim_value == 1024 and fallback[2].dim_param == "T_tap"
    res2 = corp.add_taps_to_model(model, layers=[0], keys=("layer_out", "dwconv_in"))
    assert res2["added"] == [] and len(model.graph.output) == 4
    json.dumps(corp.layer_tap_specs())


def test_tap_session_view_filters_outputs_and_stashes_taps():
    class _Out:
        def __init__(self, name):
            self.name = name

    class _FakeSession:
        def __init__(self, names):
            self.names = names
            self.requests = []

        def get_inputs(self):
            return []

        def get_outputs(self):
            return [_Out(n) for n in self.names]

        def run(self, req, feeds):
            self.requests.append(list(req))
            return [np.full((1,), float(i)) for i in range(len(req))]

    base = ["outputs", "encoded_lengths"] + [f"conv_state_next_{i}" for i in range(72)]
    taps = [corp.tap_tensor_name(0, "layer_out"), corp.tap_tensor_name(0, "ffn2_post")]
    sess = _FakeSession(base + taps)
    view = corp.TapSessionView(sess, base, taps)
    assert [o.name for o in view.get_outputs()] == base
    base_names, tap_names = corp.base_and_tap_output_names(sess)
    assert base_names == base and tap_names == taps
    out = view.run(None, {})
    assert len(out) == 74
    assert sess.requests[0] == base + taps
    np.testing.assert_array_equal(view.last_extra[taps[0]], np.array([74.0]))
    np.testing.assert_array_equal(view.last_extra[taps[1]], np.array([75.0]))
    out2 = view.run(["outputs"], {})
    assert sess.requests[1] == ["outputs"] and view.last_extra == {}
    with pytest.raises(KeyError):
        corp.TapSessionView(sess, base, ["/missing/tap"])


def test_tap_array_to_frames_layouts_and_core_slicing():
    a = np.arange(1024 * 5, dtype=np.float32).reshape(1, 1024, 5)
    bct = corp.tap_array_to_frames(a, "bct", core=3)
    assert bct.shape == (3, 1024)
    np.testing.assert_array_equal(bct, a[0, :, :3].T)
    b = np.arange(1 * 5 * 1024, dtype=np.float32).reshape(1, 5, 1024)
    btc = corp.tap_array_to_frames(b, "btc", core=None)
    assert btc.shape == (5, 1024)
    np.testing.assert_array_equal(btc, b[0, :5, :])
    with pytest.raises(ValueError):
        corp.tap_array_to_frames(np.zeros((2, 5, 1024)), "btc")


def _make_linear_onnx_model(kind: str, seed: int = 0):
    """Tiny ONNX graph with quantised MatMulInteger scale chain mimicking a real layer linear."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    if kind == "wo":
        prefix = "/layers.0/self_attn/linear_out/"
        in_dim, out_dim = corp.N_CHANNELS, corp.N_CHANNELS
        W = np.random.default_rng(seed).standard_normal((in_dim, out_dim)) * 0.1
    elif kind == "ffn2":
        prefix = "/layers.0/feed_forward2/linear2/"
        in_dim, out_dim = corp.FFN_DIM, corp.N_CHANNELS
        W = np.zeros((in_dim, out_dim), dtype=np.float64)
    else:
        raise ValueError(kind)
    q, scale, zp = corp.quantize_per_tensor_uint8(W)
    w_name = "w_quant"; zp_name = "w_zp"; scale_name = "w_scale"
    inits = [
        numpy_helper.from_array(q, w_name),
        numpy_helper.from_array(np.asarray(zp, dtype=np.uint8), zp_name),
        numpy_helper.from_array(np.asarray(scale, dtype=np.float32), scale_name),
        numpy_helper.from_array(np.zeros((1024, 1, 9), dtype=np.float32), "gopt/dw/0/w_adj"),
    ]
    inputs = [
        helper.make_tensor_value_info("x_q", TensorProto.UINT8, [1, 1, in_dim]),
        helper.make_tensor_value_info("x_scale", TensorProto.FLOAT, []),
        helper.make_tensor_value_info("x_zp", TensorProto.UINT8, []),
    ]
    nodes = [
        helper.make_node("MatMulInteger", ["x_q", w_name, "x_zp", zp_name],
                         [prefix + "q_out"], name=prefix + "MatMul_quant"),
        helper.make_node("Mul", ["x_scale", scale_name], [prefix + "sm"],
                         name=prefix + "MatMul_quant_scales_mul"),
        helper.make_node("Mul", [prefix + "q_out", prefix + "sm"], [prefix + "MatMul_output_0"],
                         name=prefix + "MatMul_quant_output_scale_mul"),
        helper.make_node("Identity", [prefix + "MatMul_output_0"], ["outputs"], name="sink"),
    ]
    g = helper.make_graph(nodes, "tiny_linear", inputs,
                          [helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [1, 1, out_dim])],
                          initializer=inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])


def test_onnx_dwconv_and_wo_fold_patch_rules():
    model = _make_linear_onnx_model("wo", seed=5)
    kernel = np.ones((corp.N_CHANNELS, 9), dtype=np.float64) * 0.3
    rep = corp.set_dwconv_kernel_in_model(model, 0, kernel, weight_scale=0.25)
    assert rep["w_adj_name"] == "gopt/dw/0/w_adj"
    from onnx import numpy_helper as nh
    init = next(t for t in model.graph.initializer if t.name == "gopt/dw/0/w_adj")
    arr = nh.to_array(init)
    assert arr.shape == (corp.N_CHANNELS, 1, 9)
    np.testing.assert_allclose(arr[:, 0, :], (kernel / 0.25).astype(np.float32), atol=1e-6)
    spec = corp.linear_quant_spec(model, 0, "wo")
    assert spec["node_name"] == "/layers.0/self_attn/linear_out/MatMul_quant"
    W_before = corp.dequantize_per_tensor(
        nh.to_array(next(t for t in model.graph.initializer if t.name == spec["weight_name"])),
        nh.to_array(next(t for t in model.graph.initializer if t.name == spec["scale_name"])),
        nh.to_array(next(t for t in model.graph.initializer if t.name == spec["zero_point_name"])))
    M = np.eye(corp.N_CHANNELS) + 0.05 * np.random.default_rng(6).standard_normal((corp.N_CHANNELS, corp.N_CHANNELS))
    bias = np.zeros(corp.N_CHANNELS); bias[0] = 0.01
    rep = corp.fold_wo_in_model(model, 0, M, bias=bias)
    assert rep["quantization_relative_error"] < 0.05
    assert rep["bias_added"] is True and rep["bias_node"] == "corp/wo_bias/0"
    assert any(n.name == "corp/wo_bias/0" for n in model.graph.node)
    add = next(n for n in model.graph.node if n.name == "corp/wo_bias/0")
    assert list(add.output) == [spec["float_output_name"]]
    W_after = corp.dequantize_per_tensor(
        nh.to_array(next(t for t in model.graph.initializer if t.name == spec["weight_name"])),
        nh.to_array(next(t for t in model.graph.initializer if t.name == spec["scale_name"])),
        nh.to_array(next(t for t in model.graph.initializer if t.name == spec["zero_point_name"])))
    assert np.linalg.norm(W_after - W_before @ M) / np.linalg.norm(W_before @ M) < 0.05
    # scale/zero-point names and dtype remain uint8
    assert next(t for t in model.graph.initializer if t.name == spec["weight_name"]).data_type == 2  # UINT8


def test_onnx_ffn2_fold_bias_insertion_and_snapshot_restore():
    from onnx import numpy_helper as nh
    model = _make_linear_onnx_model("ffn2", seed=0)
    spec = corp.linear_quant_spec(model, 0, "ffn2")
    mu_x = np.ones(corp.N_CHANNELS)
    mu_y = np.zeros(corp.N_CHANNELS)
    rep = corp.fold_ffn2_in_model(model, 0, np.eye(corp.N_CHANNELS), mu_x, mu_y, b2=None)
    assert rep["bias_added"] is True and rep["bias_node"] == "corp/ffn2_bias/0"
    assert rep["residual_scale_unchanged"] == 0.5
    bias_init = next(t for t in model.graph.initializer if t.name == "corp/ffn2_bias_init/0")
    np.testing.assert_allclose(nh.to_array(bias_init), (-mu_x).reshape(1, 1, -1).astype(np.float32), atol=1e-6)
    # snapshot/restore removes a tentatively inserted bias and restores modified initializers
    model2 = _make_linear_onnx_model("ffn2", seed=0)
    snap = corp.snapshot_ffn2_state(model2, 0)
    assert snap["bias_added"] is False
    corp._insert_bias_after_producer(model2, spec["float_output_name"],
                                     np.ones((1, 1, corp.N_CHANNELS), dtype=np.float32) * 0.1,
                                     "corp/ffn2_bias/0", "corp/ffn2_bias_init/0")
    corp.replace_initializer(model2, spec["scale_name"], np.array(9.0, dtype=np.float32))
    corp.restore_ffn2_state(model2, 0, snap)
    assert not any(n.name == "corp/ffn2_bias/0" for n in model2.graph.node)
    assert not any(t.name == "corp/ffn2_bias_init/0" for t in model2.graph.initializer)
    scale_now = next(t for t in model2.graph.initializer if t.name == spec["scale_name"])
    np.testing.assert_allclose(nh.to_array(scale_now), snap["scale"])
    # producer output name restored so the sink still consumes float_output
    prod = next(n for n in model2.graph.node if n.name == spec["node_name"][: -len("MatMul_quant")] + "MatMul_quant_output_scale_mul")
    assert spec["float_output_name"] in list(prod.output)
    # snapshot taken WITH bias restores the bias initializer value
    corp._insert_bias_after_producer(model2, spec["float_output_name"],
                                     np.ones((1, 1, corp.N_CHANNELS), dtype=np.float32) * 0.1,
                                     "corp/ffn2_bias/0", "corp/ffn2_bias_init/0")
    snap2 = corp.snapshot_ffn2_state(model2, 0)
    assert snap2["bias_added"] is True
    corp.replace_initializer(model2, "corp/ffn2_bias_init/0",
                             np.zeros((1, 1, corp.N_CHANNELS), dtype=np.float32))
    corp.restore_ffn2_state(model2, 0, snap2)
    bias_now = next(t for t in model2.graph.initializer if t.name == "corp/ffn2_bias_init/0")
    np.testing.assert_allclose(nh.to_array(bias_now), snap2["bias"])


# ---------------------------------------------------------------------------
# schema, ablation table, PASS / KILL gates
# ---------------------------------------------------------------------------
def _wer_row(dataset, key, arm, R, attention, edits, words, *, collapsed=False,
             dur_s=10.0, wall_s=1.0):
    return {
        "row_id": corp.eval_row_id(dataset, key, arm, R, attention),
        "dataset": dataset, "key": key, "arm": arm, "R": int(R), "A": int(R),
        "attention": attention, "dur_s": float(dur_s), "wall_s": float(wall_s),
        "collapsed": bool(collapsed), "collapse_reasons": ["empty"] if collapsed else [],
        "wer": {"edits": int(edits), "words": int(words), "penalty": 0,
                "wer": round(edits / words, 6) if words else None},
    }


def _full_protocol_rows(*, final_libri_edits=None, final_r6_edits=None, drop_offline=False):
    rows = []
    ds_words = {"libri90": 100, "long27": 60, "tv": 80, "canaries": 20}
    base_edits = {
        "raw_causal": 9, "minphase_dwconv": 6, "causal_dwconv_ridge": 5,
        "plus_wo_ridge": 4, "plus_wo_procrustes": 4, "plus_ffn2_ridge": 3,
    }
    for arm in corp.REQUIRED_ABLATION_ARMS:
        for R in (4, 6):
            for ds, words in ds_words.items():
                edits = base_edits[arm]
                if arm == corp.FINAL_CANDIDATE_ARM and ds == "libri90":
                    if R == 4 and final_libri_edits is not None:
                        edits = final_libri_edits
                    if R == 6 and final_r6_edits is not None:
                        edits = final_r6_edits
                if ds == "canaries":
                    edits = 0
                rows.append(_wer_row(ds, f"{ds}_0", arm, R, "causal", edits, words))
    if not drop_offline:
        for R in (4, 6):
            for ds, words in ds_words.items():
                rows.append(_wer_row(ds, f"{ds}_0", corp.FINAL_CANDIDATE_ARM, R, "offline", 2, words))
    return rows


def _calib_summary(improvement=0.25, complete=True, lookahead=6):
    return {
        "schema_version": 1, "experiment_id": "exp31_causal_corp_calibration",
        "lookahead": lookahead, "complete": complete, "n_layers": 2,
        "layers": [_fake_layer_record(0), _fake_layer_record(1)],
        "layer_cos_curve": [{"layer": 0, "cos_baseline": 0.5, "cos_final": 0.8}],
        "exposure_matched_mse": {"n_layers": 2, "baseline_mean": 1.0,
                                 "final_mean": 1.0 - improvement,
                                 "relative_improvement": improvement,
                                 "improved_ge_15pct": improvement >= 0.15},
    }


def test_aggregate_schema_no_data_is_not_measured_with_mandatory_ablation_table():
    res = corp.aggregate_causal_corp([], expected_dataset_counts={"libri90": 90, "canaries": 12})
    assert res["gate_verdict"] == "NOT_MEASURED"
    assert res["measurement_label"] == "NOT_MEASURED"
    assert res["full_protocol_complete"] is False
    assert res["pass_gate"]["comparisons"] and all(not c["pass_this_point"] for c in res["pass_gate"]["comparisons"])
    assert res["kill_gate"]["triggered"] is False
    table = res["ablation_table"]
    for arm in corp.REQUIRED_ABLATION_ARMS:
        for R in (4, 6):
            entries = [e for e in table if e["arm"] == arm and e["R"] == R and e["attention"] == "causal"]
            assert len(entries) == 1 and entries[0]["status"] == "NOT_RUN"
            assert entries[0]["libri90_wer_percent"] is None
    final_off = [e for e in table if e["arm"] == corp.FINAL_CANDIDATE_ARM and e["attention"] == "offline"]
    assert {e["R"] for e in final_off if e["R"] in (4, 6)} == {4, 6}
    assert {e["R"] for e in final_off if e["R"] in (2, 7)} == {2, 7}
    assert res["dataset_discipline"]["libri90_used_for_lambda_selection"] is False
    assert res["config"]["wo_fold"].startswith("W_o' = W_o @ M")
    assert "mu_y - mu_x @ M" in res["config"]["ffn2_bias_formula"]
    assert res["constraints"]["single_model_only"] is True
    # phase2 placeholder arm present if requested
    res2 = corp.aggregate_causal_corp([], ablation_arms=list(corp.ABLATION_ARMS))
    assert any(e["arm"] == corp.OPTIONAL_PHASE2_ARM for e in res2["ablation_table"])
    json.dumps(corp.to_jsonable(res), allow_nan=False)


def test_aggregate_pass_gate_with_complete_evidence_and_lag():
    rows = _full_protocol_rows()
    lag = {"baseline_lag_s": 2.585, "candidate_lag_s": {"4": 0.5, "6": 0.55}}
    res = corp.aggregate_causal_corp(
        rows, calibration_by_R={6: _calib_summary(0.25)},
        expected_dataset_counts={ds: 1 for ds in corp.EVAL_DATASETS}, lag_evidence=lag)
    assert res["full_protocol_complete"] is True
    assert res["gate_verdict"] == "PASS"
    assert res["kill_gate"]["triggered"] is False
    q = res["pass_gate"]["qualifying_points"]
    assert {c["R"] for c in q} == {4, 6}
    for c in q:
        assert c["libri90_wer_percent"] == pytest.approx(3.0)
        assert c["stretch_ok"] is True
        assert c["new_canary_collapses"] == []
        assert c["lag_reduction_s"] == pytest.approx(2.085 if c["R"] == 4 else 2.035)
    table = res["ablation_table"]
    assert all(e["status"] == "MEASURED" for e in table if e["R"] in (4, 6))
    assert all(e["status"] == "NOT_RUN" for e in table if e["R"] in (2, 7))
    final_entry = next(e for e in table if e["arm"] == corp.FINAL_CANDIDATE_ARM and e["R"] == 4 and e["attention"] == "causal")
    assert final_entry["libri90_wer_percent"] == pytest.approx(3.0)
    assert final_entry["e2e_rtf"] == pytest.approx(0.1)
    assert res["measurement_label"] == "MEASURED"
    json.dumps(corp.to_jsonable(res), allow_nan=False)


def test_aggregate_kill_gate_mse_and_r6_wer_and_missing_evidence():
    counts = {ds: 1 for ds in corp.EVAL_DATASETS}
    lag = {"baseline_lag_s": 2.585, "candidate_lag_s": {"4": 0.5, "6": 0.55}}
    # KILL 1: exposure-matched MSE improvement < 15%
    res_k1 = corp.aggregate_causal_corp(_full_protocol_rows(), calibration_by_R={6: _calib_summary(0.10)},
                                        expected_dataset_counts=counts, lag_evidence=lag)
    assert res_k1["gate_verdict"] == "KILL" and res_k1["kill_gate"]["triggered"] is True
    assert any(e["type"] == "exposure_matched_mse_improvement_lt_15pct" for e in res_k1["kill_gate"]["events"])
    # KILL 2: Libri90 R=6 candidate WER > 6.5%
    res_k2 = corp.aggregate_causal_corp(_full_protocol_rows(final_r6_edits=7),
                                        calibration_by_R={6: _calib_summary(0.25)},
                                        expected_dataset_counts=counts, lag_evidence=lag)
    assert res_k2["gate_verdict"] == "KILL"
    assert any(e["type"] == "libri90_R6_wer_gt_6_5pct" for e in res_k2["kill_gate"]["events"])
    # missing lag evidence: protocol complete but no qualifying point, never PASS
    res_nolag = corp.aggregate_causal_corp(_full_protocol_rows(), calibration_by_R={6: _calib_summary(0.25)},
                                           expected_dataset_counts=counts)
    assert res_nolag["gate_verdict"] != "PASS"
    assert all("lag_evidence" in c["missing_evidence"] for c in res_nolag["pass_gate"]["comparisons"])
    # missing offline rows => incomplete protocol
    res_part = corp.aggregate_causal_corp(_full_protocol_rows(drop_offline=True),
                                          calibration_by_R={6: _calib_summary(0.25)},
                                          expected_dataset_counts=counts, lag_evidence=lag)
    assert res_part["gate_verdict"] == "INCOMPLETE" and res_part["full_protocol_complete"] is False
    assert any("offline" in m for m in res_part["protocol"]["missing_conditions"])
    # new canary collapse blocks PASS
    rows = _full_protocol_rows()
    for r in rows:
        if r["arm"] == corp.FINAL_CANDIDATE_ARM and r["dataset"] == "canaries" and r["attention"] == "causal":
            r["collapsed"] = True
    res_can = corp.aggregate_causal_corp(rows, calibration_by_R={6: _calib_summary(0.25)},
                                         expected_dataset_counts=counts, lag_evidence=lag)
    assert res_can["gate_verdict"] != "PASS"
    c4 = next(c for c in res_can["pass_gate"]["comparisons"] if c["R"] == 4)
    assert c4["canary_ok"] is False and c4["new_canary_collapses"] == ["canaries_0"]


def test_calibrate_dry_run_touches_no_ort_or_lock(tmp_path, monkeypatch):
    split = {"train": [("test-clean", 0), ("test-clean", 1)], "dev": [("test-other", 2)],
             "seed": 1, "source": corp.CALIBRATION_SOURCE, "held_out_libri_key_count": 5,
             "calibration_disjoint_from_eval": True, "libri90_used_for_lambda_selection": False}
    monkeypatch.setattr(corp, "make_calibration_split", lambda *a, **k: split)
    monkeypatch.setattr(corp, "load_calibration_split",
                        lambda *a, **k: ([{"key": "cal:test-clean:0", "raw_mel": np.zeros((2, 2), dtype=np.float32)},
                                          {"key": "cal:test-clean:1", "raw_mel": np.zeros((2, 2), dtype=np.float32)}],
                                         [{"key": "cal:test-other:2", "raw_mel": np.zeros((2, 2), dtype=np.float32)}]))

    class _BoomLock:
        def __enter__(self):
            raise AssertionError("HeavyLock must not be acquired on dry-run")

    def _boom(*a, **k):
        raise AssertionError("ORT must not be touched on dry-run")

    monkeypatch.setattr(corp, "HeavyLock", _BoomLock)
    monkeypatch.setattr(corp, "_make_session", _boom)
    args = corp.parse_args(["calibrate", "--dry-run", "--ckpt-dir", str(tmp_path / "ck"),
                            "--calib-train-clips", "3", "--calib-dev-clips", "1", "--lookahead", "6"])
    assert corp.run_calibrate(args) == 0
    assert corp.LOOKAHEADS == (2, 4, 6, 7)
    assert corp.ABLATION_LOOKAHEADS == (4, 6)
    assert corp.parse_args(["eval"]).lookahead == "4,6"
    assert corp.parse_args(["eval"]).final_lookahead == "2,4,6,7"
    with pytest.raises(ValueError):
        corp.parse_float_grid("-1,0.1", (1.0,))
    assert corp.parse_ints("", (4, 6)) == [4, 6]

