"""Pure tests for Wave-17 Step-4 JMT-FIR (NO ORT, real inference, lock, or real models).

ONNX graph numerics use onnx.reference on tiny synthetic fp32 joiners only.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp32_jmt_fir as jmt  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


# ---------------------------------------------------------------------------
# Small fixtures
# ---------------------------------------------------------------------------
def tiny_weights(seed=1, *, d_enc=6, d_joint=3, token_dim=5):
    rng = np.random.default_rng(seed)
    logit_dim = token_dim + jmt.DURATION_DIM
    return jmt.JoinerWeights(
        W_enc=(0.2 * rng.standard_normal((d_enc, d_joint))).astype(np.float32),
        W_pred=(0.2 * rng.standard_normal((d_joint, d_joint))).astype(np.float32),
        W_J=(0.2 * rng.standard_normal((d_joint, logit_dim))).astype(np.float32),
        b_enc=(0.03 * rng.standard_normal(d_joint)).astype(np.float32),
        b_pred=(0.03 * rng.standard_normal(d_joint)).astype(np.float32),
        b_J=(0.03 * rng.standard_normal(logit_dim)).astype(np.float32),
    )


def real_shape_weights(seed=2):
    return tiny_weights(seed, d_enc=jmt.ENC_DIM, d_joint=jmt.JOINT_DIM, token_dim=jmt.TOKEN_DIM)


def pairs(split, start, count):
    return [(split, i) for i in range(start, start + count)]


def split_book(*, n_train=180, n_dev=40):
    # Non-overlapping pairs with exact 20 clean + 10 other dev_screen.
    return {
        "calib_train": pairs("test-clean", 0, (n_train + 1) // 2) + pairs("test-other", 1000, n_train // 2),
        "calib_dev": pairs("test-clean", 200, (n_dev + 1) // 2) + pairs("test-other", 1200, n_dev // 2),
        "dev_screen": pairs("test-clean", 400, 20) + pairs("test-other", 1400, 10),
    }


def pooled(wer, *, blank=0.5, empty=0, loops=0, n=30):
    return {"oasr_wer_percent": float(wer), "oasr_wer": {"scorer": "hf_open_asr_leaderboard"},
            "blank_rate": float(blank), "empty_count": int(empty),
            "loop_4gram_count": int(loops), "n_clips": int(n)}


def fit_public(cid, rank, pointwise, kl=1.0):
    return {"candidate_id": cid, "rank": rank, "pointwise": pointwise,
            "selected_lambda_rel": 1e-3, "calib_dev": {"baseline": {"combined_kl": kl + 0.2},
            "adapted": {"combined_kl": kl}}}


# ---------------------------------------------------------------------------
# Dequantization and correct right-singular U
# ---------------------------------------------------------------------------
def test_dequantize_joiner_reads_uint8_affine_weights_and_biases():
    pytest.importorskip("onnx")
    from onnx import helper, numpy_helper
    w = tiny_weights(4)
    inits = []
    for stem, arr in (("onnx::MatMul_27", w.W_enc), ("onnx::MatMul_28", w.W_pred),
                      ("onnx::MatMul_29", w.W_J)):
        scale, zp = np.float32(0.25), np.uint8(3)
        q = np.rint(arr / scale + float(zp)).clip(0, 255).astype(np.uint8)
        expected = (q.astype(np.float32) - float(zp)) * scale
        inits += [numpy_helper.from_array(q, stem + "_quantized"),
                  numpy_helper.from_array(scale, stem + "_scale"),
                  numpy_helper.from_array(zp, stem + "_zero_point")]
        if stem.endswith("27"):
            w_expected_enc = expected
        elif stem.endswith("28"):
            w_expected_pred = expected
        else:
            w_expected_j = expected
    inits += [numpy_helper.from_array(w.b_enc, "enc.bias"), numpy_helper.from_array(w.b_pred, "pred.bias"),
              numpy_helper.from_array(w.b_J, "joint_net.2.bias")]
    graph = helper.make_graph([], "tiny_dequant", [], [], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    got = jmt.dequantize_joiner(model, require_real_shapes=False)
    np.testing.assert_allclose(got.W_enc, w_expected_enc, rtol=0, atol=0)
    np.testing.assert_allclose(got.W_pred, w_expected_pred, rtol=0, atol=0)
    np.testing.assert_allclose(got.W_J, w_expected_j, rtol=0, atol=0)
    assert got.W_enc.dtype == np.float32
    np.testing.assert_array_equal(got.b_J, w.b_J)


def test_invalid_dequantization_scale_is_a_clean_named_error():
    inits = {"bad_quantized": np.asarray([1], dtype=np.uint8),
             "bad_scale": np.asarray(0.0, dtype=np.float32),
             "bad_zero_point": np.asarray(0, dtype=np.uint8)}
    with pytest.raises(ValueError, match="bad"):
        jmt._dequant_initializer(inits, "bad")


def test_right_singular_basis_is_vt_of_w_enc_transpose_not_left_vectors():
    rng = np.random.default_rng(17)
    w = rng.standard_normal((20, 8)).astype(np.float32)
    u32, singular = jmt.right_singular_bottleneck(w, 5)
    _left, s, vt = np.linalg.svd(w.astype(np.float64).T, full_matrices=False)
    np.testing.assert_allclose(singular, s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u32, vt[:5].T, atol=1e-6)
    assert u32.shape == (20, 5)
    np.testing.assert_allclose(u32.T @ u32, np.eye(5), atol=1e-6)
    x = rng.standard_normal((11, 20)).astype(np.float32)
    np.testing.assert_allclose(x @ u32, x @ vt[:5].T, atol=1e-5)
    # The right basis has 20 rows; the 8-row left basis cannot represent x U.
    assert _left.shape == (8, 8)
    with pytest.raises(ValueError):
        jmt.right_singular_bottleneck(w, 9)


def test_rank_truncation_is_nested_and_approximation_is_explicit():
    w = real_shape_weights().W_enc
    u64, _ = jmt.right_singular_bottleneck(w, 64)
    u32, _ = jmt.right_singular_bottleneck(w, 32)
    # A single full SVD is used by the runner; these are exactly nested there.
    assert u64.shape == (1024, 64) and u32.shape == (1024, 32)
    # Singular-vector signs can differ between independent LAPACK calls, so
    # compare subspace projectors rather than demanding sign equality here.
    np.testing.assert_allclose(u32 @ u32.T, (u64[:, :32] @ u64[:, :32].T), atol=2e-4)


# ---------------------------------------------------------------------------
# Temporal features: chunk-clamped, delta=0, four edge features, pointwise
# ---------------------------------------------------------------------------
def test_temporal_phi_repeats_real_edges_no_zero_pad_or_cross_chunk_history():
    chunks = [np.asarray([[1.0], [2.0], [3.0]], dtype=np.float32),
              np.asarray([[101.0], [102.0], [103.0], [104.0], [105.0]], dtype=np.float32)]
    phi = jmt.build_temporal_features(chunks, core_q=5, lookahead=3)
    left, right, k = jmt.temporal_tau(3)
    assert (left, right, k) == (4, 2, 7)
    assert phi.shape == (8, 11)  # 7*r + four edge features
    np.testing.assert_array_equal(phi[0, :7], [1, 1, 1, 1, 1, 2, 3])
    np.testing.assert_array_equal(phi[1, :7], [1, 1, 1, 1, 2, 3, 3])
    np.testing.assert_array_equal(phi[2, :7], [1, 1, 1, 2, 3, 3, 3])
    # First frame of chunk 1 repeats 101, never sees 3 from chunk 0.
    np.testing.assert_array_equal(phi[3, :7], [101, 101, 101, 101, 101, 102, 103])
    assert not np.any(phi[:, :7] == 0)
    np.testing.assert_allclose(phi[0, 7:], [0.0, 1.0, 0.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(phi[3, 7:], [0.0, 1.0, 0.0, 0.0], atol=1e-7)
    # j=4 >= Q-2, and chunk_index=1.
    np.testing.assert_allclose(phi[-1, 7:], [math.sin(4 * math.pi / 5), math.cos(4 * math.pi / 5), 1.0, 0.0])


def test_temporal_phi_short_final_chunk_and_a_zero_stay_clamped():
    x = [np.arange(1, 13, dtype=np.float32).reshape(6, 2)]
    phi = jmt.build_temporal_features(x, core_q=6, lookahead=0)
    assert jmt.temporal_tau(0) == (4, 0, 5)
    assert phi.shape == (6, 14)
    np.testing.assert_array_equal(phi[0, :10], [1, 2, 1, 2, 1, 2, 1, 2, 1, 2])
    # A=0 has four real causal frames and the center; no right samples exist.
    np.testing.assert_array_equal(phi[-1, :10], [3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    with pytest.raises(ValueError):
        jmt.build_temporal_features([np.zeros((7, 2), dtype=np.float32)], core_q=6, lookahead=0)


def test_pointwise_control_has_current_frame_edges_and_unit_window_only():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5, 3)).astype(np.float32)
    phi = jmt.build_temporal_features([x], core_q=5, lookahead=4, pointwise=True)
    assert phi.shape == (5, 3 + 4)
    np.testing.assert_array_equal(phi[:, :3], x)
    for j in range(5):
        np.testing.assert_allclose(phi[j, 3:], jmt.edge_features(j, 5, 0))
    assert jmt.DELTA == 0 and jmt.SHARED_MASK_COUNT == 1


# ---------------------------------------------------------------------------
# Gini weights and the sole shared weighted ridge Gram
# ---------------------------------------------------------------------------
def test_gini_uncertainty_formula_token_and_duration_heads():
    logits = np.zeros((2, jmt.LOGIT_DIM), dtype=np.float32)
    w = jmt.gini_uncertainty_weights(logits)
    expected = (1 - 1 / jmt.TOKEN_DIM) + 0.5 * (1 - 1 / jmt.DURATION_DIM) + 1e-3
    np.testing.assert_allclose(w, [expected, expected], rtol=1e-12)
    logits[1, 0] = 30.0
    logits[1, jmt.TOKEN_DIM + 2] = 30.0
    peaked = jmt.gini_uncertainty_weights(logits)
    assert peaked[1] < peaked[0]
    assert peaked[1] == pytest.approx(1e-3, abs=2e-6)
    with pytest.raises(ValueError):
        jmt.gini_uncertainty_weights(np.zeros((2, 10)))


def test_shared_weighted_ridge_matches_augmented_weighted_least_squares():
    rng = np.random.default_rng(31)
    n, p, out = 90, 6, 4
    x = rng.standard_normal((n, p))
    y = rng.standard_normal((n, out))
    w = 0.01 + rng.random(n)
    acc = jmt.SharedGramAccumulator(p, out)
    acc.update(x[:30], y[:30], w[:30])
    acc.update(x[30:], y[30:], w[30:])
    assert acc.G.shape == (p, p)  # NOT [out,p,p]: one shared m=1 Gram
    np.testing.assert_allclose(acc.G, (x.T * w) @ x, atol=1e-10)
    np.testing.assert_allclose(acc.RHS, (x.T * w) @ y, atol=1e-10)
    lam_rel = 0.07
    v, lam = acc.solve(lam_rel)
    assert lam == pytest.approx(lam_rel * np.trace(acc.G) / p)
    sw = np.sqrt(w)
    xa = np.vstack([x * sw[:, None], math.sqrt(lam) * np.eye(p)])
    ya = np.vstack([y * sw[:, None], np.zeros((p, out))])
    expected = np.linalg.lstsq(xa, ya, rcond=None)[0]
    np.testing.assert_allclose(v, expected, rtol=1e-9, atol=1e-9)
    # Normal equations independently verify the solve orientation [p,out].
    np.testing.assert_allclose((acc.G + lam * np.eye(p)) @ v, acc.RHS, rtol=1e-9, atol=1e-9)


def test_gini_weighted_residual_fit_recovers_shared_v():
    rng = np.random.default_rng(32)
    x = rng.standard_normal((160, 5))
    true_v = rng.standard_normal((5, 3))
    y = x @ true_v
    w = 0.2 + rng.random(160)
    acc = jmt.SharedGramAccumulator(5, 3)
    acc.update(x, y, w)
    v, _ = acc.solve(1e-12)
    np.testing.assert_allclose(v, true_v, atol=1e-9)


# ---------------------------------------------------------------------------
# Teacher forcing and runtime predictor/frame alignment
# ---------------------------------------------------------------------------
class TinyDecoder:
    def __init__(self, d=3, token_dim=5):
        self.d = d
        self.token_dim = token_dim
        self.tokens = [f"▁t{i}" for i in range(token_dim)]

    def run_dec(self, token, states):
        out = np.full((1, self.d, 1), float(token), dtype=np.float32)
        new_states = [np.full_like(states[0], float(token)), np.full_like(states[1], float(token))]
        return out, new_states


def test_teacher_trace_skipped_frames_have_no_invented_state_and_delta_zero_target():
    w = tiny_weights(8)
    dec = TinyDecoder(d=w.joint_dim, token_dim=w.token_dim)
    hidden = np.random.default_rng(8).standard_normal((6, w.enc_dim)).astype(np.float32)
    original_join = jmt.joiner_logits_pairs

    def forced_logits(weights, enc, pred, correction=None):
        logits, z = original_join(weights, enc, pred, correction)
        # Force nonblank + duration=2 at t=0, then blanks with forced skip=1.
        logits[:] = -10
        t = int(np.argmin(np.linalg.norm(hidden - enc, axis=1)))
        if t == 0:
            logits[0, 1] = 10
            logits[0, weights.token_dim + 2] = 20
        else:
            logits[0, weights.token_dim - 1] = 10
            logits[0, weights.token_dim] = 20  # production blank+skip0 -> skip1
        return logits, z

    with mock.patch.object(jmt, "joiner_logits_pairs", side_effect=forced_logits):
        teacher = jmt.teacher_forced_trace(hidden, dec, w)
        # Patch affects only teacher creation; restore the real function for z_stream.
        with mock.patch.object(jmt, "joiner_logits_pairs", original_join):
            target = jmt.aligned_training_target(teacher, hidden + 0.25, w)
    np.testing.assert_array_equal(teacher["frames"], [0, 2, 3, 4, 5])
    assert 1 not in teacher["frames"]  # no fake predictor state for skipped t=1
    expected_z = (hidden + 0.25)[teacher["frames"]] @ w.W_enc + w.b_enc
    np.testing.assert_allclose(target["z_stream"], expected_z, atol=1e-6)
    np.testing.assert_allclose(target["residual"], teacher["z_off"] - expected_z, atol=1e-6)


def test_teacher_target_allows_repeated_frame_for_duration_zero_emissions():
    w = tiny_weights(8)
    dec = TinyDecoder(d=w.joint_dim, token_dim=w.token_dim)
    hidden = np.random.default_rng(81).standard_normal((2, w.enc_dim)).astype(np.float32)
    original_join = jmt.joiner_logits_pairs
    calls = {"n": 0}

    def forced_logits(weights, enc, pred, correction=None):
        logits, z = original_join(weights, enc, pred, correction)
        logits[:] = -10
        logits[0, 1] = 10  # nonblank at the same frame
        duration = 0 if calls["n"] == 0 else 2
        logits[0, weights.token_dim + duration] = 20
        calls["n"] += 1
        return logits, z

    with mock.patch.object(jmt, "joiner_logits_pairs", side_effect=forced_logits):
        teacher = jmt.teacher_forced_trace(hidden, dec, w)
        with mock.patch.object(jmt, "joiner_logits_pairs", original_join):
            target = jmt.aligned_training_target(teacher, hidden, w)
    np.testing.assert_array_equal(teacher["frames"], [0, 0])
    assert target["residual"].shape == (2, w.joint_dim)


class FakeProductionTDT:
    """Deterministic 1025-way/5-duration fake; no ORT."""
    VOCAB = jmt.TOKEN_DIM
    BLANK = jmt.BLANK_ID
    N_DUR = jmt.DURATION_DIM
    MAX_TOK = jmt.MAX_TOKENS_PER_FRAME

    def __init__(self):
        self.tokens = [f"▁w{i % 7}" for i in range(jmt.TOKEN_DIM)]
        self.events = []

    def run_dec(self, token, states):
        self.events.append(("dec", int(token)))
        out = np.full((1, jmt.JOINT_DIM, 1), float(token), dtype=np.float32)
        new_states = [np.full_like(states[0], float(token)), np.full_like(states[1], float(token))]
        return out, new_states

    def join(self, enc_frame, dec_out):
        t = int(round(float(enc_frame.reshape(-1)[0])))
        previous = int(round(float(np.asarray(dec_out).reshape(-1)[0])))
        self.events.append(("join", t, previous))
        logits = np.full(jmt.LOGIT_DIM, -20.0, dtype=np.float32)
        # Include nonblank emissions and duration=2 skips, plus blank+0->1.
        if (t + previous) % 3:
            logits[1 + t % 4] = 5.0
        else:
            logits[jmt.BLANK_ID] = 5.0
        logits[jmt.TOKEN_DIM + (2 if t % 4 == 0 else 0)] = 7.0
        return logits


def test_free_running_transition_exactly_matches_production_incremental_tdt():
    chunks = [np.arange(4, dtype=np.float32).reshape(4, 1) * np.ones((1, jmt.ENC_DIM), dtype=np.float32),
              np.arange(4, 9, dtype=np.float32).reshape(5, 1) * np.ones((1, jmt.ENC_DIM), dtype=np.float32)]
    fake0 = FakeProductionTDT()
    stock = se.IncrementalTDT(fake0)
    stock_blanks = 0
    for x in chunks:
        stock.feed(x)
        stock_blanks += int(stock.last_feed_stats["n_blank_joins"])

    fake1 = FakeProductionTDT()
    contexts = []

    def join(enc, dec, chunk, ci, local):
        contexts.append((ci, local, int(round(float(chunk[local, 0]))), float(np.asarray(dec).reshape(-1)[0])))
        return fake1.join(enc, dec)

    ours = jmt.GreedyTDTState(fake1)
    for ci, x in enumerate(chunks):
        ours.feed(x, ci, join)
    assert ours.text == stock.text
    assert ours.next_frame == stock.next_frame
    assert ours.n_joins == stock.joins
    assert ours.n_blank == stock_blanks
    assert [(r["frame"], r["token"]) for r in ours.trace] == [(r["frame"], r["token"]) for r in stock.trace]
    assert fake1.events == fake0.events
    assert any(r["frame"] == 0 for r in ours.trace) or ours.next_frame > 0
    for ci, local, center, _prev in contexts:
        assert center == (ci * 4 + local if ci == 0 else 4 + local)
    # Duration=2 really occurred; this is not a duration=0-only toy.
    assert ours.duration_hist[2] > 0


# ---------------------------------------------------------------------------
# Tiny fp32 ONNX graph / shape / numeric reference (not ORT)
# ---------------------------------------------------------------------------
def test_modified_joiner_onnx_matches_numpy_and_zero_v_is_fp32_stock():
    pytest.importorskip("onnx")
    reference = pytest.importorskip("onnx.reference")
    w = tiny_weights(19)
    rng = np.random.default_rng(19)
    rank, k = 2, 7
    u = rng.standard_normal((w.enc_dim, rank)).astype(np.float32) * 0.1
    v = rng.standard_normal((k * rank + 4, w.joint_dim)).astype(np.float32) * 0.1
    model = jmt.build_modified_joiner_model(w, u, v, core_q=5, lookahead=3, pointwise=False)
    assert all(n.op_type not in ("MatMulInteger", "DynamicQuantizeLinear", "QuantizeLinear", "DequantizeLinear")
               for n in model.graph.node)
    assert [i.name for i in model.graph.input] == ["encoder_outputs", "decoder_outputs",
                                                    "jmt_encoder_window", "jmt_edge_features"]
    assert list(model.graph.input[2].type.tensor_type.shape.dim)[-1].dim_value == k
    current = rng.standard_normal(w.enc_dim).astype(np.float32)
    window = rng.standard_normal((k, w.enc_dim)).astype(np.float32)
    predictor = rng.standard_normal(w.joint_dim).astype(np.float32)
    edges = jmt.edge_features(2, 5, 0)
    feeds = {"encoder_outputs": current.reshape(1, -1, 1), "decoder_outputs": predictor.reshape(1, -1, 1),
             "jmt_encoder_window": window.T[None], "jmt_edge_features": edges.reshape(1, 4)}
    got = reference.ReferenceEvaluator(model).run(["outputs"], feeds)[0]
    expected = jmt.modified_joiner_numpy(w, current, window, predictor, edges, u, v)
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)

    zero = jmt.build_modified_joiner_model(w, u, np.zeros_like(v), core_q=5, lookahead=3, pointwise=False)
    off = reference.ReferenceEvaluator(zero).run(["outputs"], feeds)[0]
    base, _ = jmt.joiner_logits_pairs(w, current, predictor)
    np.testing.assert_allclose(off.reshape(1, -1), base, rtol=2e-5, atol=2e-5)


def test_pointwise_onnx_shape_and_runtime_clamped_window_feed():
    pytest.importorskip("onnx")
    reference = pytest.importorskip("onnx.reference")
    w = tiny_weights(20)
    rng = np.random.default_rng(20)
    u = rng.standard_normal((w.enc_dim, 2)).astype(np.float32) * 0.1
    v = rng.standard_normal((2 + 4, w.joint_dim)).astype(np.float32) * 0.1
    model = jmt.build_modified_joiner_model(w, u, v, core_q=5, lookahead=3, pointwise=True)
    assert model.graph.input[2].type.tensor_type.shape.dim[-1].dim_value == 1
    x = rng.standard_normal((3, w.enc_dim)).astype(np.float32)
    idx = jmt.clamped_window_indices(0, len(x), 0, 0)
    window = x[idx]
    pred = rng.standard_normal(w.joint_dim).astype(np.float32)
    edges = jmt.edge_features(0, 5, 0)
    feeds = {"encoder_outputs": x[0].reshape(1, -1, 1), "decoder_outputs": pred.reshape(1, -1, 1),
             "jmt_encoder_window": window.T[None], "jmt_edge_features": edges.reshape(1, 4)}
    got = reference.ReferenceEvaluator(model).run(["outputs"], feeds)[0]
    expected = jmt.modified_joiner_numpy(w, x[0], window, pred, edges, u, v)
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-5)


def test_tiny_joiner_serializer_size_guard(tmp_path):
    w = tiny_weights(21)
    u = np.ones((w.enc_dim, 1), dtype=np.float32)
    v = np.ones((1 + 4, w.joint_dim), dtype=np.float32)
    model = jmt.build_modified_joiner_model(w, u, v, core_q=5, lookahead=3, pointwise=True)
    rec = jmt.save_tiny_joiner(model, tmp_path / "tiny.onnx")
    assert rec["bytes"] < 100_000
    assert Path(rec["path"]).exists()


# ---------------------------------------------------------------------------
# calib_dev lambda selection and teacher-forced metrics
# ---------------------------------------------------------------------------
def make_fit_cache(key, n=42, seed=1):
    rng = np.random.default_rng(seed)
    u_true = np.linalg.qr(rng.standard_normal((jmt.ENC_DIM, jmt.MAX_RANK)))[0].astype(np.float32)
    b = rng.standard_normal((n, jmt.MAX_RANK)).astype(np.float32) * 0.1
    z = rng.standard_normal((n, jmt.JOINT_DIM)).astype(np.float32) * 0.1
    pred = rng.standard_normal((n, jmt.JOINT_DIM)).astype(np.float32) * 0.1
    teacher = rng.standard_normal((n, jmt.LOGIT_DIM)).astype(np.float32)
    return {
        "stream_hidden": rng.standard_normal((n, jmt.ENC_DIM)).astype(np.float32),
        "bottleneck": b, "z_stream": z, "residual": rng.standard_normal((n, jmt.JOINT_DIM)).astype(np.float32),
        "predictor": pred, "teacher_logits": teacher, "teacher_frames": np.arange(n, dtype=np.int64),
        "teacher_token_at_join": np.full(n, jmt.BLANK_ID, dtype=np.int64),
        "chunk_ptr": np.asarray(list(range(0, n, 5)) + [n], dtype=np.int64),
        "chunk_enc_s": np.full(len(range(0, n, 5)), 0.1),
        "meta": {"signature": {"key": key}},
    }, u_true


def test_fit_lambda_requires_free_running_calib_dev_oasr_and_solve_time_is_measured(tmp_path, monkeypatch):
    train0, u = make_fit_cache("train0", 44, 1)
    train1, _ = make_fit_cache("train1", 44, 2)
    dev, _ = make_fit_cache("dev0", 44, 3)
    monkeypatch.setattr(jmt, "LAM_REL_GRID", (0.01, 1.0))
    rec, grid = jmt.fit_candidate([train0, train1], [dev], real_shape_weights(), u, rank=32,
                                  pointwise=True, core_q=5, lookahead=3, joiner_sha="abc", store_dir=tmp_path)
    choices = rec["lambda_candidates"]
    assert rec["selected_lambda_rel"] is None and rec["calib_dev"] is None
    assert "PENDING free-running pooled oasr_wer" in rec["lambda_selection"]
    assert rec["n_train_rows"] == 88 and rec["n_dev_rows"] == 44
    assert all(c["solve_wall_s"] >= 0 for c in choices)
    assert grid["lam00"]["U"].shape == (1024, 32) and grid["lam00"]["V"].shape == (36, 640)
    with pytest.raises(jmt.ProbeError, match="incomplete"):
        jmt.select_lambda_oasr(rec, {})
    # lam00 wins OASR even when lam01 has better teacher KL: OASR is primary.
    pools = {
        "lam00": {"n_clips": 1, "oasr_wer_percent": 4.0, "oasr_wer": {"scorer": "hf_open_asr_leaderboard"}},
        "lam01": {"n_clips": 1, "oasr_wer_percent": 5.0, "oasr_wer": {"scorer": "hf_open_asr_leaderboard"}},
    }
    rec = jmt.select_lambda_oasr(rec, pools)
    assert rec["selected_lambda_id"] == "lam00" and rec["selected_lambda_rel"] == 0.01
    assert "free-running pooled oasr_wer" in rec["lambda_selection"]
    assert rec["calib_dev_oasr_wer"]["scorer"] == "hf_open_asr_leaderboard"
    assert "not asserted" in rec["actual_solve_wall_time_note"]
    # Resume uses the same selected artifact and refuses a changed split/hash.
    rec2, grid2 = jmt.fit_candidate([train0, train1], [dev], real_shape_weights(), u, rank=32,
                                    pointwise=True, core_q=5, lookahead=3, joiner_sha="abc", store_dir=tmp_path)
    assert rec2["model_sha256"] == rec["model_sha256"]
    np.testing.assert_array_equal(grid2["lam00"]["V"], grid["lam00"]["V"])
    with pytest.raises(jmt.ProbeError):
        jmt.fit_candidate([train1, train0], [dev], real_shape_weights(), u, rank=32,
                          pointwise=True, core_q=5, lookahead=3, joiner_sha="abc", store_dir=tmp_path)
    grid2["lam00"]["V"][0, 0] += 1.0
    np.savez_compressed(tmp_path / "pointwise_r32_lam00.npz", **grid2["lam00"])
    with pytest.raises(jmt.ProbeError, match="hash mismatch"):
        jmt.fit_candidate([train0, train1], [dev], real_shape_weights(), u, rank=32,
                          pointwise=True, core_q=5, lookahead=3, joiner_sha="abc", store_dir=tmp_path)


def test_token_duration_kl_and_agreement_independent_heads():
    teacher = np.zeros((1, jmt.LOGIT_DIM), dtype=np.float32)
    student = teacher.copy()
    student[0, 0] = 2.0
    student[0, jmt.TOKEN_DIM + 1] = 3.0
    rec = jmt.kl_agreement_accumulator(student, teacher, jmt.TOKEN_DIM)
    assert rec["n"] == 1
    assert rec["token_kl_sum"] > 0 and rec["duration_kl_sum"] > 0
    assert rec["token_agree"] == 1 and rec["duration_agree"] == 0


# ---------------------------------------------------------------------------
# Split reuse, free-running gates, metrics
# ---------------------------------------------------------------------------
def test_step3_contract_reuses_exact_splits_and_never_reselects_geometry():
    book = split_book()
    doc = {"splits": book,
           "raw_best_step3_geometry": {"core_q": 5, "lookahead": 3, "dev_screen_oasr_wer_percent": 7.25,
                                       "blank_rate": 0.61, "encoder_cache_dir": "cache"}}
    got = jmt.extract_step3_contract(doc, n_train=20, n_dev=10, held_out={("test-clean", 9999)})
    assert (got["core_q"], got["lookahead"]) == (5, 3)
    assert got["raw_dev_screen_oasr_wer_percent"] == 7.25
    assert got["splits"]["calib_train"] == book["calib_train"][:20]
    assert got["splits"]["calib_dev"] == book["calib_dev"][:10]
    assert got["splits"]["dev_screen"] == book["dev_screen"]
    memory_doc = {"splits": book,
                  "raw_best_step3_geometry": {"core_q": 5, "lookahead": 3,
                                              "dev_screen_oasr_wer_percent": 7.25,
                                              "blank_rate": 0.61, "encoder_memory_only": True,
                                              "encoder_cache_dir": None},
                  "phases": [{"encoder_cache_dir": "stale-nested-cache-path"}]}
    memory = jmt.extract_step3_contract(memory_doc, n_train=20, n_dev=10)
    assert memory["encoder_memory_only"] is True
    assert memory["encoder_cache_dir"] is None
    bad = copy.deepcopy(doc)
    bad["splits"]["dev_screen"][0] = bad["splits"]["calib_train"][0]
    with pytest.raises(ValueError, match="overlap"):
        jmt.extract_step3_contract(bad, n_train=20, n_dev=10)
    leak = copy.deepcopy(doc)
    leak["splits"]["dev_screen"][0] = ("test-clean", 9999)
    with pytest.raises(ValueError, match="intersects"):
        jmt.extract_step3_contract(leak, n_train=20, n_dev=10, held_out={("test-clean", 9999)})
    legacy_only = copy.deepcopy(doc)
    selected = legacy_only["raw_best_step3_geometry"]
    selected["whisper_proxy_wer_percent"] = selected.pop("dev_screen_oasr_wer_percent")
    with pytest.raises(ValueError, match="pooled OASR"):
        jmt.extract_step3_contract(legacy_only, n_train=20, n_dev=10)
    raw_hf_only = copy.deepcopy(doc)
    selected = raw_hf_only["raw_best_step3_geometry"]
    selected["raw_hf_wer_diagnostic_percent"] = selected.pop("dev_screen_oasr_wer_percent")
    with pytest.raises(ValueError, match="pooled OASR"):
        jmt.extract_step3_contract(raw_hf_only, n_train=20, n_dev=10)


def test_step3_nested_selected_metrics_are_bound_and_ambiguity_is_refused():
    book = split_book()
    doc = {"splits": book,
           "raw_best_step3_geometry": {"geometry": {"Q": 6, "A": 3},
                                       "metrics": {"dev_screen_oasr_wer_percent": 8.0, "blank_rate": 0.4}}}
    got = jmt.extract_step3_contract(doc, n_train=20, n_dev=10)
    assert (got["core_q"], got["lookahead"]) == (6, 3)
    assert got["raw_dev_screen_oasr_wer_percent"] == 8.0 and got["raw_blank_rate"] == 0.4
    ambiguous = copy.deepcopy(doc)
    ambiguous["other_raw_arm_with_same_geometry"] = {"Q": 6, "A": 3, "dev_screen_oasr_wer_percent": 99.0}
    with pytest.raises(ValueError, match="ambiguous"):
        jmt.extract_step3_contract(ambiguous, n_train=20, n_dev=10)


def test_dev_screen_stratification_and_duplicate_validation():
    book = split_book()
    held = set()
    got = jmt.validate_split_book(book, held, n_train=20, n_dev=10)
    assert len(got["dev_screen"]) == 30
    bad = copy.deepcopy(book)
    bad["dev_screen"] = bad["dev_screen"][:29] + [bad["dev_screen"][0]]
    with pytest.raises(ValueError):
        jmt.validate_split_book(bad, held)
    bad2 = copy.deepcopy(book)
    bad2["dev_screen"][0] = ("test-other", 1500)
    with pytest.raises(ValueError, match="20 test-clean"):
        jmt.validate_split_book(bad2, held)


def gate_inputs(kl=0.5):
    fits = [fit_public("fir_r32", 32, False, kl), fit_public("fir_r64", 64, False, kl),
            fit_public("pointwise_r32", 32, True, kl), fit_public("pointwise_r64", 64, True, kl)]
    return fits


def test_pass_exact_two_pp_and_beats_pointwise_rank_on_dev_screen():
    fits = gate_inputs()
    pools = {"fir_r32": pooled(5.0), "fir_r64": pooled(5.1),
             "pointwise_r32": pooled(5.4), "pointwise_r64": pooled(5.3)}
    gate = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
    assert gate["verdict"] == "PASS"
    assert gate["selected_candidate"] == "fir_r32" and gate["selected_rank"] == 32
    assert gate["oasr_improvement_pp"] == pytest.approx(2.0)
    assert gate["selection_split"] == "dev_screen ONLY"


def test_kl_gain_without_wer_gain_is_kill_and_pointwise_is_mandatory():
    fits = gate_inputs(kl=0.1)
    pools = {"fir_r32": pooled(7.2), "fir_r64": pooled(7.1),
             "pointwise_r32": pooled(6.9), "pointwise_r64": pooled(7.0)}
    gate = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
    assert gate["verdict"] == "KILL"
    assert any("KL_gain_without_free_running_OASR_WER_gain" in x for x in gate["kill_reasons"])
    pools["fir_r32"] = pooled(4.9)
    pools["fir_r64"] = pooled(4.8)
    gate2 = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
    assert gate2["verdict"] == "PASS"  # 4.8 < best pointwise 6.9 and >=2pp
    pools["pointwise_r32"] = pooled(4.7)
    gate3 = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
    assert gate3["verdict"] == "KILL"
    assert not gate3["checks"]["beats_unweighted_pointwise"]


def test_empty_loop_blank_explosion_and_incomplete_screen_cannot_pass():
    fits = gate_inputs()
    for field, value in (("empty", 1), ("loops", 1)):
        pools = {"fir_r32": pooled(4.0, **{field: value}), "fir_r64": pooled(4.1, **{field: value}),
                 "pointwise_r32": pooled(4.5), "pointwise_r64": pooled(4.6)}
        gate = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
        assert gate["verdict"] == "KILL"
    pools = {"fir_r32": pooled(4.0, blank=0.56), "fir_r64": pooled(4.1, blank=0.56),
             "pointwise_r32": pooled(4.5), "pointwise_r64": pooled(4.6)}
    gate = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
    assert gate["verdict"] == "KILL" and not gate["checks"]["no_blank_rate_explosion"]
    pools["fir_r32"] = pooled(4.0, n=29)
    pools["fir_r64"] = pooled(4.1, n=29)
    gate = jmt.select_and_gate(fits, pools, raw_oasr_wer_percent=7.0, raw_blank_rate=0.5)
    assert gate["verdict"] == "KILL" and not gate["checks"]["complete_dev_screen_30"]


def test_free_running_pool_oasr_wer_blank_duration_recall_rtf_and_overhead():
    base = {"ref_raw": "the quick brown fox jumps over the lazy dog today",
            "hyp_raw": "the quick brown fox jumps over the lazy today",
            "legacy_whisper_proxy_wer": {"edits": 1, "words": 10, "penalty": 0},
            "n_joins": 10, "n_blank_joins": 5,
            "duration_hist": [5, 2, 2, 1, 0], "empty": False, "loop_4gram": False,
            "emitting_frame": {"teacher_emitting_frames": 4, "matched_frames": 3, "matched_frame_tokens": 2},
            "joiner_modified_s": 0.02, "joiner_raw_shadow_s": 0.01, "n_chunks": 2,
            "compute_s": 1.0, "duration_s": 4.0, "paced": False,
            "alignment_clock": "model_clock", "gate_eligible": False}
    got = jmt.pool_free_rows([base, base])
    assert got["oasr_wer_percent"] == 10.0
    assert got["oasr_wer"]["scorer"] == "hf_open_asr_leaderboard"
    assert got["oasr_wer"]["normalizer_revision"] == jmt.eval_contract.OASR_NORMALIZER_REVISION
    assert got["legacy_whisper_proxy_wer_percent"] == 10.0
    assert got["raw_hf_wer_diagnostic"] is None  # optional, and never required for gates
    assert got["alignment_clock"] == "model_clock" and not got["gate_eligible"]
    assert got["blank_rate"] == 0.5
    assert got["duration_hist"] == [10, 4, 4, 2, 0]
    assert got["emitting_frame_recall"] == 0.75
    assert got["emitting_frame_token_recall"] == 0.5
    assert got["compute_rtf"] == 0.25
    assert got["added_joiner_ort_ms_per_chunk"] == pytest.approx(5.0)


def test_oasr_pool_normalizes_case_compounds_raw_hf_diagnostic_and_raw_checkpoint(tmp_path):
    row = {"ref_raw": "Hello, world!", "hyp_raw": "hello world",
           "raw_hf_wer_diagnostic": {"scorer": "hf_wer"},
           "legacy_whisper_proxy_wer": {"edits": 0, "words": 2, "penalty": 0},
           "n_joins": 1, "n_blank_joins": 0, "duration_hist": [1, 0, 0, 0, 0],
           "empty": False, "loop_4gram": False,
           "emitting_frame": {"teacher_emitting_frames": 1, "matched_frames": 1, "matched_frame_tokens": 1},
           "joiner_modified_s": 0.01, "joiner_raw_shadow_s": 0.005, "n_chunks": 1,
           "compute_s": 0.1, "duration_s": 1.0, "alignment_clock": "model_clock",
           "paced": True, "gate_eligible": True,
           "tokens": [{"wall_lag_s": 0.25}, {"wall_lag_s": 0.35}]}
    got = jmt.pool_free_rows([row])
    assert got["oasr_wer_percent"] == 0.0
    assert got["raw_hf_wer_diagnostic_percent"] == 100.0
    assert got["raw_hf_wer_diagnostic"]["scorer"] == "hf_wer"
    assert got["legacy_whisper_proxy_wer_percent"] == 0.0
    assert got["paced"] and got["gate_eligible"]
    assert got["wall_lag_s_stats"]["mean"] == pytest.approx(0.3)
    compound = copy.deepcopy(row)
    compound["ref_raw"], compound["hyp_raw"] = "a white paper", "a whitepaper"
    compound_pool = jmt.pool_free_rows([compound])
    assert compound_pool["oasr_wer_percent"] == 0.0
    assert compound_pool["raw_hf_wer_diagnostic_percent"] > 0.0
    ckpt = jmt.FreeEvalCheckpoint(tmp_path / "ck", {"schema": 3})
    ckpt.append("candidate", {"key": "utt", "ref_raw": "Hello, world!", "hyp_raw": "hello world"})
    resumed = jmt.FreeEvalCheckpoint(tmp_path / "ck", {"schema": 3}).get("candidate", "utt")
    assert resumed["ref_raw"] == "Hello, world!" and resumed["hyp_raw"] == "hello world"
    with pytest.raises(jmt.ProbeError, match="raw ref_raw/hyp_raw"):
        ckpt.append("bad", {"key": "bad", "ref": "legacy-only", "text": "legacy-only"})


def test_loop_and_emitting_frame_recall_definitions():
    text = " ".join(["a b c d"] * 4)
    assert jmt.loop_4gram(text)
    assert not jmt.loop_4gram("a b c d e f")
    trace = [{"frame": 2, "token": 8}, {"frame": 4, "token": 9}, {"frame": 7, "token": 3}]
    got = jmt.emitting_frame_recall(trace, np.asarray([2, 4, 6]), np.asarray([8, 5, 3]))
    assert got["recall"] == pytest.approx(2 / 3)
    assert got["token_recall"] == pytest.approx(1 / 3)
    duplicate_teacher = np.asarray([2, 2, 4])
    duplicate_tokens = np.asarray([8, 9, 3])
    duplicate_hyp = [{"frame": 2, "token": 8}, {"frame": 2, "token": 9}, {"frame": 4, "token": 3}]
    unique = jmt.emitting_frame_recall(duplicate_hyp, duplicate_teacher, duplicate_tokens)
    assert unique["teacher_emitting_frames"] == 2 and unique["hyp_emitting_frames"] == 2
    assert unique["recall"] == 1.0 and unique["token_recall"] == 1.0
    with pytest.raises(jmt.AlignmentError):
        jmt.emitting_frame_recall(trace, np.asarray([2, 4]), np.asarray([8]))


# ---------------------------------------------------------------------------
# Cache/resume, runtime preflight, frozen/locked guard
# ---------------------------------------------------------------------------
def test_feature_cache_compressed_resume_and_signature_refusal(tmp_path):
    store = jmt.FeatureStore(tmp_path)
    item = {"key": "test-clean:1", "raw_mel": np.ones((128, 8), dtype=np.float32)}
    u = np.ones((1024, 64), dtype=np.float32)
    sig = jmt.feature_signature(item, "calib_train", 5, 3, "joiner", u)
    n, t = 2, 3
    arrays = {"stream_hidden": np.ones((t, 1024), dtype=np.float32),
              "bottleneck": np.ones((t, 64), dtype=np.float32),
              "z_stream": np.ones((n, 640), dtype=np.float32), "residual": np.ones((n, 640), dtype=np.float32),
              "predictor": np.ones((n, 640), dtype=np.float32), "teacher_logits": np.ones((n, 1030), dtype=np.float32),
              "teacher_frames": np.asarray([0, 2]), "teacher_token_at_join": np.asarray([1024, 1024]),
              "chunk_ptr": np.asarray([0, 3]), "chunk_enc_s": np.asarray([0.2])}
    store.save(sig, arrays, {"teacher_text": "x"})
    got = store.load(sig)
    np.testing.assert_array_equal(got["teacher_frames"], [0, 2])
    assert got["meta"]["public"]["teacher_text"] == "x"
    bad = dict(sig, core_q=6)
    with pytest.raises(jmt.ProbeError, match="signature mismatch"):
        store.load(bad)


def test_ort_version_threads_and_two_gib_disk_floor(tmp_path):
    assert jmt.require_ort_122("1.22.0") == "1.22.0"
    with pytest.raises(jmt.ProbeError):
        jmt.require_ort_122("1.21.0")
    assert jmt.REQUIRED_THREADS == 2 and jmt.MIN_FREE_BYTES == 2 * 1024 ** 3
    rec = jmt.disk_space_preflight(tmp_path, usage=lambda _p: SimpleNamespace(free=jmt.MIN_FREE_BYTES))
    assert rec["ok"]
    with pytest.raises(jmt.ProbeError):
        jmt.disk_space_preflight(tmp_path, usage=lambda _p: SimpleNamespace(free=jmt.MIN_FREE_BYTES - 1))
    with pytest.raises(ValueError):
        jmt.disk_space_preflight(tmp_path, min_free_bytes=jmt.MIN_FREE_BYTES - 1)


def test_encoder_cache_miss_refused_before_large_build(tmp_path):
    missing = tmp_path / "missing.onnx"
    with mock.patch.object(jmt.se, "_cache_file", return_value=missing):
        with pytest.raises(jmt.ProbeError, match="cache HIT required"):
            jmt.require_encoder_cache_hit("encoder.onnx", tmp_path, 5, ())
    existing = mock.Mock()
    existing.exists.return_value = True
    existing.stat.return_value = SimpleNamespace(st_size=20_000_000)
    existing.__str__ = lambda _self: str(tmp_path / "cached.onnx")
    with mock.patch.object(jmt.se, "_cache_file", return_value=existing), \
         mock.patch.object(jmt, "sha256_file", return_value="hash"):
        got = jmt.require_encoder_cache_hit("encoder.onnx", tmp_path, 5, ())
    assert got["large_encoder_serialization"] is False


def test_encoder_memory_only_contract_requires_explicit_opt_in():
    with pytest.raises(jmt.ProbeError, match="memory-only"):
        jmt.require_encoder_cache_hit("encoder.onnx", None, 5, ())
    got = jmt.require_encoder_cache_hit("encoder.onnx", None, 5, (), allow_memory_only=True)
    assert got["memory_only"] is True
    assert got["large_encoder_serialization"] is False
    assert got["encoder_cache_path"] is None


def frozen_probe_fixture(tmp_path):
    model_path = tmp_path / "fit.npz"
    np.savez_compressed(model_path, U=np.ones((2, 2), dtype=np.float32), V=np.ones((3, 2), dtype=np.float32))
    cid = "fir_r32"
    gate = {"verdict": "PASS", "selected_candidate": cid, "checks": {"all_required": True}}
    fit = {"candidate_id": cid, "rank": 32, "pointwise": False, "selected_lambda_rel": 0.01,
           "lambda_selection": "minimum free-running pooled oasr_wer on calib_dev ONLY",
           "calib_dev_oasr_wer": {"scorer": "hf_open_asr_leaderboard"},
           "tau_left": 4, "tau_right": 2, "model_path": str(model_path),
           "model_sha256": jmt.sha256_file(model_path)}
    joiner = tmp_path / "joiner.int8.onnx"
    joiner.write_bytes(b"tiny")
    return {"gate": gate,
            "calibration": {"n_train": 180, "n_dev": 40, "lambda_selected_on": "calib_dev",
                            "rank_selected_on": "dev_screen", "libri90_or_canaries_used": False},
            "fixed_method": {"delta": 0, "m_shared_gram": 1, "active_channel_masks": False},
            "geometry": {"core_q": 5, "lookahead": 3}, "fit_candidates": [fit],
            "free_running_dev_screen": {cid: {"oasr_wer_percent": 4.0}},
            "models": {"joiner_path": str(joiner), "joiner_sha256": "j", "step3_sha256": "s",
                       "encoder_cache": {"encoder_cache_path": "cached", "encoder_cache_sha256": "e"}},
            "splits": split_book(n_train=180, n_dev=40)}


def test_freeze_and_locked_guard_require_pass_180_40_hash_and_one_shot(tmp_path):
    probe = frozen_probe_fixture(tmp_path)
    frozen = jmt.freeze_passing_probe(probe)
    allowed = jmt.assert_locked_eval_allowed(frozen, frozen["freeze_sha256"], once_marker_exists=False)
    assert allowed["selection_frozen"]
    assert allowed["primary_wer_scorer"] == "hf_open_asr_leaderboard"
    with pytest.raises(jmt.LockedEvalRefused, match="already"):
        jmt.assert_locked_eval_allowed(frozen, frozen["freeze_sha256"], once_marker_exists=True)
    with pytest.raises(jmt.LockedEvalRefused, match="hash mismatch"):
        jmt.assert_locked_eval_allowed(frozen, "0" * 64)
    changed = copy.deepcopy(frozen)
    changed["frozen_config"]["lambda_rel"] = 1.0
    with pytest.raises(jmt.LockedEvalRefused):
        jmt.assert_locked_eval_allowed(changed, changed["freeze_sha256"])
    evidence_changed = copy.deepcopy(frozen)
    evidence_changed["free_running_dev_screen"]["fir_r32"]["oasr_wer_percent"] = 0.0
    with pytest.raises(jmt.LockedEvalRefused, match="evidence changed"):
        jmt.assert_locked_eval_allowed(evidence_changed, frozen["freeze_sha256"])
    early = copy.deepcopy(probe)
    early["calibration"] = {"n_train": 20, "n_dev": 10}
    with pytest.raises(jmt.LockedEvalRefused, match="180/40"):
        jmt.freeze_passing_probe(early)
    failed = copy.deepcopy(probe)
    failed["gate"]["verdict"] = "KILL"
    with pytest.raises(jmt.LockedEvalRefused):
        jmt.freeze_passing_probe(failed)


def test_cli_has_no_delta_or_active_mask_sweep_and_locked_requires_hash():
    with pytest.raises(SystemExit):
        jmt.parse_args(["locked-eval"])
    args = jmt.parse_args(["probe", "--dry-run"])
    assert args.calib_train_clips == 20 and args.calib_dev_clips == 10
    forbidden = [a for a in sys.argv if "delta-sweep" in a or "active-mask" in a]
    assert not forbidden
    assert jmt.DELTA == 0 and jmt.SHARED_MASK_COUNT == 1
