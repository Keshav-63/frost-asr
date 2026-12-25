"""Pure NumPy/ONNX unit tests for Wave-17 Step 2 unconfounded exp31 offline control.

No ORT session/inference, no heavy lock, no git; model tests use tiny synthetic ONNX
graphs (layer count 1-2) and synthetic checkpoints under pytest tmp_path.
"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import wave17_step2_corp_control as step2
from experiments import wave17_eval_contract as eval_contract
from experiments import exp31_causal_corp as corp


# ---------------------------------------------------------------------------
# synthetic checkpoint / ONNX builders
# ---------------------------------------------------------------------------
def _write_synthetic_ckpt(tmp_path: Path, *, n_layers: int = 2,
                          wo_methods=("ridge", "identity"),
                          ffn2_layers=(0,), seed: int = 7):
    rng = np.random.default_rng(seed)
    calib_root = tmp_path / "exp31_ckpt"
    run_dir = calib_root / "R4"
    (run_dir / "folds").mkdir(parents=True)
    encoder = tmp_path / "encoder.fake.onnx"
    encoder.write_bytes(b"fake encoder bytes for signature test")
    recs = []
    for l in range(n_layers):
        method = str(wo_methods[l])
        kernel = rng.standard_normal((corp.N_CHANNELS, corp.KERNEL_SIZE)).astype(np.float64)
        arrays = {
            "dwconv_kernel": kernel,
            "wo_ridge_M": rng.standard_normal((corp.N_CHANNELS, corp.N_CHANNELS)).astype(np.float32),
            "wo_procrustes_Q": rng.standard_normal((corp.N_CHANNELS, corp.N_CHANNELS)).astype(np.float32),
            "ffn2_applied": np.array(l in ffn2_layers, dtype=bool),
        }
        if l in ffn2_layers:
            arrays["ffn2_M"] = rng.standard_normal((corp.N_CHANNELS, corp.N_CHANNELS)).astype(np.float32)
            arrays["ffn2_bias"] = rng.standard_normal(corp.N_CHANNELS).astype(np.float32)
        np.savez(run_dir / "folds" / f"layer_{l:02d}.npz", **arrays)
        rec = {
            "layer": l,
            "lookahead": 4,
            "dwconv": {"kernel_sha256": corp.sha256_array(kernel)},
            "wo": {"selected_method": method, "selected_name": method,
                   "apply": {"bias_added": False}},
            "ffn2": {"applied": l in ffn2_layers},
        }
        recs.append(rec)
    (run_dir / "layers.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    sig = {"schema": 1, "experiment_id": "exp31_causal_corp_calibrate",
           "lookahead": 4, "encoder_sha256": corp.sha256_file(encoder)}
    (run_dir / "run_signature.json").write_text(json.dumps(sig), encoding="utf-8")
    return calib_root, encoder, sig


def _make_full_one_layer_model(seed: int = 11):
    """Synthetic one-layer model with stock centered conv + W_o + FFN2 quant chains."""
    import onnx  # noqa: F401
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    q_dw = rng.integers(0, 256, size=(corp.N_CHANNELS, 1, corp.KERNEL_SIZE), dtype=np.uint8)
    zp_dw = np.uint8(123)
    scale_dw = np.float32(0.25)
    w_adj = (q_dw.astype(np.float32) - np.float32(int(zp_dw))).astype(np.float32)

    W_o = rng.standard_normal((corp.N_CHANNELS, corp.N_CHANNELS)) * 0.02
    qw, sw, zw = corp.quantize_per_tensor_uint8(W_o)
    W2 = np.zeros((corp.FFN_DIM, corp.N_CHANNELS), dtype=np.float64)
    W2[:16] = rng.standard_normal((16, corp.N_CHANNELS)) * 0.02
    q2, s2, z2 = corp.quantize_per_tensor_uint8(W2)

    inits = [
        numpy_helper.from_array(w_adj, "gopt/dw/0/w_adj"),
        numpy_helper.from_array(np.zeros((1, corp.N_CHANNELS, 1), dtype=np.float32), "gopt/dw/0/bias"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 4], dtype=np.int64), "convsub/rightpad"),
        numpy_helper.from_array(np.array([16], dtype=np.int64), "convsub/state_starts"),
        numpy_helper.from_array(np.array([20], dtype=np.int64), "convsub/state_ends"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "convsub/state_axes"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "convsub/state_steps"),
        numpy_helper.from_array(qw, "wo_w"),
        numpy_helper.from_array(np.asarray(zw, dtype=np.uint8), "wo_zp"),
        numpy_helper.from_array(np.asarray(sw, dtype=np.float32), "wo_scale"),
        numpy_helper.from_array(q2, "ffn2_w"),
        numpy_helper.from_array(np.asarray(z2, dtype=np.uint8), "ffn2_zp"),
        numpy_helper.from_array(np.asarray(s2, dtype=np.float32), "ffn2_scale"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "res_scale"),
    ]
    inputs = [
        helper.make_tensor_value_info("dummy", TensorProto.FLOAT, [1, corp.N_CHANNELS, "T"]),
        helper.make_tensor_value_info("conv_state_0", TensorProto.FLOAT, [1, corp.N_CHANNELS, 4]),
        helper.make_tensor_value_info("length", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("x_q", TensorProto.UINT8, [1, 1, corp.N_CHANNELS]),
        helper.make_tensor_value_info("x_scale", TensorProto.FLOAT, []),
        helper.make_tensor_value_info("x_zp", TensorProto.UINT8, []),
        helper.make_tensor_value_info("f_q", TensorProto.UINT8, [1, 1, corp.FFN_DIM]),
        helper.make_tensor_value_info("f_scale", TensorProto.FLOAT, []),
        helper.make_tensor_value_info("f_zp", TensorProto.UINT8, []),
    ]
    wo_p = "/layers.0/self_attn/linear_out/"
    ff_p = "/layers.0/feed_forward2/linear2/"
    nodes = [
        helper.make_node("Identity", ["dummy"], ["/layers.0/conv/Where_output_0"], name="where0"),
        helper.make_node("Concat", ["conv_state_0", "/layers.0/conv/Where_output_0"],
                         ["convsub/conv_in_0"], name="convsub/concat_cache_0", axis=2),
        helper.make_node("Pad", ["convsub/conv_in_0", "convsub/rightpad"],
                         ["/layers.0/conv/depthwise_conv/Pad_output_0"],
                         name="/layers.0/conv/depthwise_conv/Pad", mode="constant"),
        helper.make_node("Slice", ["convsub/conv_in_0", "convsub/state_starts", "convsub/state_ends",
                                   "convsub/state_axes", "convsub/state_steps"],
                         ["conv_state_next_0"], name="convsub/state_slice_0"),
        helper.make_node("Identity", ["dummy"], ["gopt/dw/0/x_adj"], name="dw_xadj0"),
        helper.make_node("Conv", ["gopt/dw/0/x_adj", "gopt/dw/0/w_adj"], ["gopt/dw/0/acc"],
                         name="gopt/dw/0/conv_exact", group=corp.N_CHANNELS,
                         kernel_shape=[corp.KERNEL_SIZE], pads=[0, 0], strides=[1], dilations=[1]),
        helper.make_node("MatMulInteger", ["x_q", "wo_w", "x_zp", "wo_zp"],
                         [wo_p + "q_out"], name=wo_p + "MatMul_quant"),
        helper.make_node("Mul", ["x_scale", "wo_scale"], [wo_p + "sm"],
                         name=wo_p + "MatMul_quant_scales_mul"),
        helper.make_node("Mul", [wo_p + "q_out", wo_p + "sm"], [wo_p + "MatMul_output_0"],
                         name=wo_p + "MatMul_quant_output_scale_mul"),
        helper.make_node("MatMulInteger", ["f_q", "ffn2_w", "f_zp", "ffn2_zp"],
                         [ff_p + "q_out"], name=ff_p + "MatMul_quant"),
        helper.make_node("Mul", ["f_scale", "ffn2_scale"], [ff_p + "sm"],
                         name=ff_p + "MatMul_quant_scales_mul"),
        helper.make_node("Mul", [ff_p + "q_out", ff_p + "sm"], [ff_p + "MatMul_output_0"],
                         name=ff_p + "MatMul_quant_output_scale_mul"),
        helper.make_node("Mul", [ff_p + "MatMul_output_0", "res_scale"], ["mul_out"],
                         name="/layers.0/Mul_1"),
        helper.make_node("Identity", ["mul_out"], ["outputs"], name="sink_outputs"),
        helper.make_node("Identity", ["length"], ["encoded_lengths"], name="sink_len"),
    ]
    outputs = [
        helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [1, "T", corp.N_CHANNELS]),
        helper.make_tensor_value_info("encoded_lengths", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("conv_state_next_0", TensorProto.FLOAT, [1, corp.N_CHANNELS, 4]),
    ]
    graph = helper.make_graph(nodes, "tiny_stock_corp", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    specs = [{"layer": 0, "q": q_dw, "scale": np.asarray(scale_dw),
              "zero_point": np.asarray(zp_dw)}]
    return model, specs


def _make_conv_only_model(channels: int = 4, seed: int = 3):
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    q_dw = rng.integers(0, 256, size=(channels, 1, corp.KERNEL_SIZE), dtype=np.uint8)
    zp_dw = np.uint8(100)
    w_adj = (q_dw.astype(np.float32) - np.float32(int(zp_dw))).astype(np.float32)
    inits = [
        numpy_helper.from_array(w_adj, "gopt/dw/0/w_adj"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 4], dtype=np.int64), "convsub/rightpad"),
        numpy_helper.from_array(np.array([16], dtype=np.int64), "convsub/state_starts"),
        numpy_helper.from_array(np.array([20], dtype=np.int64), "convsub/state_ends"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "convsub/state_axes"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "convsub/state_steps"),
    ]
    inputs = [
        helper.make_tensor_value_info("dummy", TensorProto.FLOAT, [1, channels, "T"]),
        helper.make_tensor_value_info("conv_state_0", TensorProto.FLOAT, [1, channels, 4]),
    ]
    nodes = [
        helper.make_node("Identity", ["dummy"], ["/layers.0/conv/Where_output_0"], name="where0"),
        helper.make_node("Concat", ["conv_state_0", "/layers.0/conv/Where_output_0"],
                         ["convsub/conv_in_0"], name="convsub/concat_cache_0", axis=2),
        helper.make_node("Pad", ["convsub/conv_in_0", "convsub/rightpad"], ["pad_out"],
                         name="/layers.0/conv/depthwise_conv/Pad", mode="constant"),
        helper.make_node("Slice", ["convsub/conv_in_0", "convsub/state_starts", "convsub/state_ends",
                                   "convsub/state_axes", "convsub/state_steps"],
                         ["conv_state_next_0"], name="convsub/state_slice_0"),
        helper.make_node("Identity", ["dummy"], ["gopt/dw/0/x_adj"], name="dw_xadj0"),
        helper.make_node("Conv", ["gopt/dw/0/x_adj", "gopt/dw/0/w_adj"], ["acc"],
                         name="gopt/dw/0/conv_exact", group=channels,
                         kernel_shape=[corp.KERNEL_SIZE], pads=[0, 0], strides=[1], dilations=[1]),
    ]
    outputs = [
        helper.make_tensor_value_info("conv_state_next_0", TensorProto.FLOAT, [1, channels, 4]),
    ]
    graph = helper.make_graph(nodes, "tiny_conv", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    specs = [{"layer": 0, "q": q_dw, "scale": np.asarray(np.float32(0.25)),
              "zero_point": np.asarray(zp_dw)}]
    return model, specs


def _fake_offline_row(ref: str, hyp: str, *, legacy_edits: int, legacy_words: int,
                     legacy_wer: float, key: str = "test-clean:0") -> dict:
    return {
        "evaluation_text": hyp, "committed_text": hyp,
        "wer": {"edits": legacy_edits, "words": legacy_words, "penalty": 0, "wer": legacy_wer},
        "committed_wer": {"edits": legacy_edits, "words": legacy_words,
                          "penalty": 0, "wer": legacy_wer},
        "normalizer": "running_aligned_Q16_A4", "dur_s": 3.505,
        "key": key, "ref": ref,
    }


# ---------------------------------------------------------------------------
# CLI / version / disk preflight
# ---------------------------------------------------------------------------
def test_cli_defaults_requested_output_and_constraints():
    args = step2.parse_args([])
    assert str(args.out).replace("\\", "/").endswith("results/wave17_step2_corp_control.json")
    assert args.lookahead == 4 and args.threads == 2
    assert args.min_free_gb == 2.0
    assert args.dataset == "libri90"
    assert step2.parse_keys(args.keys) == ["test-clean:0", "test-clean:43"]
    assert str(args.encoder).replace("\\", "/").endswith("models-native/parakeet06b-v2/encoder.int8.onnx")
    assert str(args.calib_root).replace("\\", "/").endswith(
        "Temp/opencode/wave16/exp31_causal_corp_ckpt_tiny")
    assert step2.controlled_arm_name(4) == "controlled_stock_centered_plus_r4_wo_ffn2"
    assert step2.parse_keys("a,b,a") == ["a", "b"]
    with pytest.raises(ValueError):
        step2.parse_keys(" , ")


def test_ort_version_validation_strict_major_minor():
    assert step2.validate_ort_version("1.22.0", "1.22") == "1.22.0"
    assert step2.validate_ort_version("1.22.1", "1.22") == "1.22.1"
    assert step2.validate_ort_version("1.22", "1.22") == "1.22"
    for bad in ("1.21.9", "1.23.0", "2.22.0", "1.2.22", "bad", ""):
        with pytest.raises(RuntimeError):
            step2.validate_ort_version(bad, "1.22")


def test_disk_preflight_requires_two_gib(monkeypatch, tmp_path):
    class _Usage:
        def __init__(self, free):
            self.free = int(free)
            self.total = int(4 * 1024 ** 3)

    monkeypatch.setattr(step2.shutil, "disk_usage", lambda p: _Usage(3 * 1024 ** 3))
    ok = step2.disk_preflight(tmp_path, 2.0)
    assert ok["passed"] is True and ok["free_gb"] == 3.0
    assert ok["required_bytes"] == int(2.0 * 1024 ** 3)

    monkeypatch.setattr(step2.shutil, "disk_usage", lambda p: _Usage(2 * 1024 ** 3 - 1))
    with pytest.raises(RuntimeError, match="disk preflight failed"):
        step2.disk_preflight(tmp_path, 2.0)


# ---------------------------------------------------------------------------
# fold plan
# ---------------------------------------------------------------------------
def test_build_fold_plan_metadata_hashes_and_no_arrays(tmp_path):
    calib_root, encoder, sig = _write_synthetic_ckpt(tmp_path, n_layers=2,
                                                     ffn2_layers=(0,))
    plan = step2.build_fold_plan(calib_root, 4, encoder_sha256=corp.sha256_file(encoder),
                                 n_layers=2)
    assert plan["complete"] is True and plan["n_layers"] == 2
    assert plan["counts"]["n_wo_folds"] == 1
    assert plan["counts"]["n_ffn2_folds"] == 1
    assert plan["counts"]["n_identity_wo"] == 1
    assert plan["counts"]["ffn2_applied_layers"] == [0]
    assert plan["counts"]["wo_methods"] == {"ridge": 1, "identity": 1}
    assert plan["run_signature"]["sha256"] == corp.sha256_file(calib_root / "R4" / "run_signature.json")
    l0, l1 = plan["layers"]
    assert l0["wo"]["applied"] is True and l0["wo"]["matrix_key"] == "wo_ridge_M"
    assert l0["ffn2"]["applied"] is True and l0["ffn2"]["matrix_sha256"]
    assert l0["ffn2"]["bias_sha256"] and l0["dwconv_saved"]["hash_match"] is True
    assert l0["dwconv_saved"]["applied"] is False
    assert l1["wo"]["applied"] is False and l1["wo"]["matrix_sha256"] is None
    assert l1["ffn2"]["applied"] is False and l1["ffn2"]["matrix_sha256"] is None
    # metadata only: JSON-safe and does not embed 1024x1024 matrices
    text = json.dumps(plan, allow_nan=False)
    assert len(text) < 20_000
    assert "wo_ridge_M" in text and "matrix_sha256" in text
    # encoder hash mismatch / incomplete checkpoint
    with pytest.raises(ValueError):
        step2.build_fold_plan(calib_root, 4, encoder_sha256="0" * 64, n_layers=2)
    with pytest.raises(ValueError):
        step2.build_fold_plan(calib_root, 4, n_layers=3)
    # tampered saved kernel hash must be rejected at plan load
    arrs = corp._load_fold_arrays(calib_root, 4, 0)
    recs = [json.loads(x) for x in
            (calib_root / "R4" / "layers.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    recs[0]["dwconv"]["kernel_sha256"] = "f" * 64
    (calib_root / "R4" / "layers.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dwconv_kernel sha256"):
        step2.build_fold_plan(calib_root, 4, n_layers=2)


# ---------------------------------------------------------------------------
# stock centered DWConv audit
# ---------------------------------------------------------------------------
def test_stock_centered_dwconv_audit_passes_stock_and_rejects_causal():
    model, specs = _make_conv_only_model(channels=4)
    audit = step2.stock_centered_dwconv_audit(
        model, specs, layers=[0], expected_channels=None, check_io_counts=False)
    assert audit["passed"] is True
    assert audit["digest"] == audit["expected_digest"]
    item = audit["layers"][0]
    assert item["stock_centered"] is True
    assert item["w_adj_matches_stock_source"] is True
    assert item["rightpad"] == [0, 0, 0, 0, 0, 4]
    assert item["state_starts"] == [16] and item["state_ends"] == [20]
    assert item["conv_state_input_width"] == 4 and item["conv_state_next_output_width"] == 4
    assert audit["no_exp12_causal_initializers"] is True

    # Mimic the old confounded causal student: different kernel + causal pad/state width.
    from onnx import TensorProto, helper, numpy_helper
    g = model.graph
    kernel = np.ones((4, 9), dtype=np.float64) * 0.3
    corp.replace_initializer(model, "gopt/dw/0/w_adj",
                             corp.dwconv_to_w_adj(kernel, specs[0]["scale"]))
    pad = next(n for n in g.node if n.name == "/layers.0/conv/depthwise_conv/Pad")
    g.initializer.append(numpy_helper.from_array(np.zeros(6, dtype=np.int64), "exp12/layer0/causal_pads"))
    pad.input[1] = "exp12/layer0/causal_pads"
    sl = next(n for n in g.node if n.name == "convsub/state_slice_0")
    g.initializer.append(numpy_helper.from_array(np.array([24], dtype=np.int64), "exp12/layer0/state_end"))
    sl.input[2] = "exp12/layer0/state_end"
    for vi in list(g.input) + list(g.output):
        if vi.name in ("conv_state_0", "conv_state_next_0"):
            vi.type.tensor_type.shape.dim[-1].dim_value = 8
    bad = step2.stock_centered_dwconv_audit(
        model, specs, layers=[0], expected_channels=None, check_io_counts=False)
    assert bad["passed"] is False
    b0 = bad["layers"][0]
    assert b0["w_adj_matches_stock_source"] is False
    assert b0["pad_ok"] is False and b0["state_ok"] is False
    assert b0["state_widths_ok"] is False
    assert bad["no_exp12_causal_initializers"] is False
    with pytest.raises(AssertionError):
        step2.assert_stock_centered_dwconv(model, specs, layers=[0],
                                           expected_channels=None, check_io_counts=False)


# ---------------------------------------------------------------------------
# applying only W_o / accepted FFN2 folds to stock model
# ---------------------------------------------------------------------------
def test_apply_saved_wo_ffn2_folds_to_stock_model_verifies_hashes(tmp_path):
    calib_root, encoder, _ = _write_synthetic_ckpt(
        tmp_path, n_layers=1, wo_methods=("ridge",), ffn2_layers=(0,), seed=13)
    plan = step2.build_fold_plan(calib_root, 4, encoder_sha256=corp.sha256_file(encoder),
                                 n_layers=1)
    model, specs = _make_full_one_layer_model(seed=17)
    pre_conv = step2.stock_centered_dwconv_audit(
        model, specs, layers=[0], expected_channels=corp.N_CHANNELS, check_io_counts=False)
    assert pre_conv["passed"] is True
    w_adj_before = corp._init_array(model.graph, "gopt/dw/0/w_adj").copy()
    pre_digest = step2.linear_stock_digest(model, layers=[0])
    assert step2.assert_no_fold_nodes(model)["passed"] is True

    audit = step2.apply_and_verify_stock_folds(model, plan, specs)
    assert audit["passed"] is True
    assert audit["n_wo_folds_applied"] == 1 and audit["n_ffn2_folds_applied"] == 1
    layer = audit["layers"][0]
    assert layer["passed"] is True
    # W_o folded weight hash matches independently recomputed expected fold
    assert layer["wo"]["weight_hash_match"] is True
    assert layer["wo"]["expected_folded_weight_sha256"] == layer["wo"]["applied_folded_weight_sha256"]
    assert layer["wo"]["saved_matrix_sha256"] == layer["wo"]["reloaded_matrix_sha256"]
    assert layer["wo"]["applied_folded_weight_sha256"] != layer["wo"]["orig_weight_sha256"]
    assert layer["wo"]["no_wo_bias_node"] is True
    # FFN2 folded weight + folded bias Add node/hash
    assert layer["ffn2"]["weight_hash_match"] is True
    assert layer["ffn2"]["bias_hash_match"] is True
    assert layer["ffn2"]["bias_insertion_ok"] is True
    assert layer["ffn2"]["bias_added"] is True
    assert layer["ffn2"]["expected_bias_1_1_d_sha256"] == layer["ffn2"]["applied_bias_1_1_d_sha256"]
    assert any(n.name == "corp/ffn2_bias/0" for n in model.graph.node)
    assert any(t.name == "corp/ffn2_bias_init/0" for t in model.graph.initializer)
    # Conv kernel untouched; saved causal kernel was NOT applied
    w_adj_after = corp._init_array(model.graph, "gopt/dw/0/w_adj")
    np.testing.assert_array_equal(w_adj_before, w_adj_after)
    assert layer["dwconv"]["conv_unchanged_by_folds"] is True
    assert layer["dwconv"]["w_adj_matches_saved_causal_kernel"] is False
    post_conv = step2.stock_centered_dwconv_audit(
        model, specs, layers=[0], expected_channels=corp.N_CHANNELS, check_io_counts=False)
    assert post_conv["passed"] is True and post_conv["digest"] == pre_conv["digest"]
    assert step2.linear_stock_digest(model, layers=[0]) != pre_digest
    assert step2.assert_no_fold_nodes(model)["passed"] is False

    # tampering saved fold matrix / plan hash must be rejected before applying
    plan_bad = copy.deepcopy(plan)
    plan_bad["layers"][0]["wo"]["matrix_sha256"] = "0" * 64
    model2, specs2 = _make_full_one_layer_model(seed=17)
    with pytest.raises(ValueError, match="hash mismatch"):
        step2.apply_and_verify_stock_folds(model2, plan_bad, specs2)


def test_apply_rejects_tampered_fold_file_and_identity_passthrough(tmp_path):
    calib_root, encoder, _ = _write_synthetic_ckpt(
        tmp_path, n_layers=1, wo_methods=("identity",), ffn2_layers=(), seed=21)
    plan = step2.build_fold_plan(calib_root, 4, encoder_sha256=corp.sha256_file(encoder),
                                 n_layers=1)
    model, specs = _make_full_one_layer_model(seed=23)
    pre = step2.linear_stock_digest(model, layers=[0])
    audit = step2.apply_and_verify_stock_folds(model, plan, specs)
    assert audit["passed"] is True
    assert audit["n_wo_folds_applied"] == 0 and audit["n_ffn2_folds_applied"] == 0
    assert audit["layers"][0]["wo"]["applied"] is False
    assert audit["layers"][0]["ffn2"]["applied"] is False
    assert step2.linear_stock_digest(model, layers=[0]) == pre
    assert not any(n.name.startswith("corp/") for n in model.graph.node)
    # alter the saved npz after plan creation -> file/file matrix hash mismatch
    fold_path = calib_root / "R4" / "folds" / "layer_00.npz"
    arrs = corp._load_fold_arrays(calib_root, 4, 0)
    arrs["wo_ridge_M"] = arrs["wo_ridge_M"].copy()
    arrs["wo_ridge_M"][0, 0] += 1.0
    np.savez(fold_path, **arrs)
    model2, specs2 = _make_full_one_layer_model(seed=23)
    with pytest.raises(ValueError, match="fold file sha256 changed"):
        step2.apply_and_verify_stock_folds(model2, plan, specs2)


# ---------------------------------------------------------------------------
# OASR primary + secondary raw HF + separately labeled legacy Whisper-proxy
# ---------------------------------------------------------------------------
def test_enrich_and_summarize_use_oasr_primary_with_raw_hf_and_legacy_separate():
    refs = ["CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "THEN SHE SUDDENLY REMARKED"]
    hyps = ["Concord to its plays and mids", "But we were mine to"]
    items = [{"ref": refs[0], "dur_s": 3.505}, {"ref": refs[1], "dur_s": 1.895}]
    legacy = [(5, 8, 0.625, "test-clean:0"), (5, 4, 1.25, "test-clean:43")]
    rows = []
    for item, hyp, (edits, words, wer, key) in zip(items, hyps, legacy):
        raw = _fake_offline_row(item["ref"], hyp, legacy_edits=edits,
                                legacy_words=words, legacy_wer=wer, key=key)
        row = step2.enrich_offline_row(raw, item, None, arm="controlled_x",
                                       dataset="libri90", key=key, R=4)
        assert "wer" not in row and "committed_wer" not in row and "hf_wer" not in row
        assert row["ref"] == item["ref"] and row["hypothesis"] == hyp
        assert row["transcript"] == hyp and row["evaluation_text"] == hyp
        # primary OASR per-utterance fields
        assert row["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
        assert row["oasr_wer"]["normalizer_revision"] == eval_contract.OASR_NORMALIZER_REVISION
        assert "merge_compounds=True" in row["oasr_wer"]["implementation"]
        assert row["oasr_wer"]["wer"] == pytest.approx(
            eval_contract.oasr_wer_per_utterance(item["ref"], hyp)["wer"])
        # secondary raw HF diagnostic fields
        assert row["raw_hf_wer"]["scorer"] == "hf_wer"
        assert row["raw_hf_wer"]["transform"] == "wer_default"
        assert row["raw_hf_wer"]["jiwer_version"] == eval_contract.package_version("jiwer")
        assert row["raw_hf_wer"]["wer"] == pytest.approx(
            eval_contract.hf_wer_per_utterance(item["ref"], hyp)["wer"])
        # legacy Whisper-proxy separately named
        assert row["legacy_whisper_proxy"]["scorer"] == "whisper_proxy"
        assert row["legacy_whisper_proxy"]["wer_percent"] == pytest.approx(100.0 * wer)
        assert "NOT OASR" in row["legacy_whisper_proxy"]["note"]
        assert "NOT raw HF" in row["legacy_whisper_proxy"]["note"]
        rows.append(row)

    summary = step2.summarize_arm("controlled_x", rows)
    expected_oasr = eval_contract.oasr_wer(refs, hyps)
    expected_hf = eval_contract.hf_wer(refs, hyps)
    assert expected_oasr["pooled_wer_percent"] != pytest.approx(expected_hf["pooled_wer_percent"])
    # primary is OASR, not raw HF
    assert summary["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    assert summary["scorer"] == eval_contract.OASR_SCORER_NAME
    assert summary["normalizer_revision"] == eval_contract.OASR_NORMALIZER_REVISION
    assert summary["oasr_wer_percent"] == pytest.approx(expected_oasr["pooled_wer_percent"])
    assert summary["libri90_wer_percent"] == pytest.approx(expected_oasr["pooled_wer_percent"])
    assert summary["libri90_oasr_wer_percent"] == pytest.approx(expected_oasr["pooled_wer_percent"])
    assert summary["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
    assert summary["oasr_wer"]["pooled_wer"] == pytest.approx(expected_oasr["pooled_wer"])
    assert summary["oasr_wer"]["align_manifests_crosscheck"]["match"] is True
    assert summary["oasr_wer"]["utterances"] == expected_oasr["utterances"]
    # raw HF is secondary and numerically distinct on raw texts
    assert summary["raw_hf_wer_percent"] == pytest.approx(expected_hf["pooled_wer_percent"])
    assert summary["libri90_raw_hf_wer_percent"] == pytest.approx(expected_hf["pooled_wer_percent"])
    assert summary["raw_hf_wer"]["scorer"] == "hf_wer"
    assert summary["raw_hf_wer"]["transform"] == "wer_default"
    assert summary["raw_hf_wer"]["jiwer_version"] == expected_hf["jiwer_version"]
    assert "NOT primary OASR" in summary["raw_hf_wer_note"]
    # legacy proxy is strictly separate and equals the old 83.33% family
    leg = summary["legacy_whisper_proxy"]
    assert leg["scorer"] == "whisper_proxy"
    assert leg["wer_percent"] == pytest.approx(83.33333)
    assert leg["pooled_wer"]["edits"] == 10 and leg["pooled_wer"]["words"] == 12
    assert "NOT OASR" in leg["note"] and "NOT raw HF" in leg["note"]
    assert summary["libri90_legacy_whisper_proxy_wer_percent"] == pytest.approx(83.33333)
    json.dumps(summary, allow_nan=False)


def test_old_confounded_metadata_computes_each_scorer_under_own_name(tmp_path):
    rows = [
        {"row_id": "libri90:test-clean:0:plus_ffn2_ridge:R4:offline", "dataset": "libri90",
         "key": "test-clean:0", "arm": "plus_ffn2_ridge", "R": 4, "A": 4, "attention": "offline",
         "ref": "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS",
         "evaluation_text": "Concord to its plays and mids",
         "committed_text": "Concord to its plays and mids",
         "wer": {"edits": 5, "words": 8, "penalty": 0, "wer": 0.625},
         "committed_wer": {"edits": 5, "words": 8, "penalty": 0, "wer": 0.625}},
        {"row_id": "libri90:test-clean:43:plus_ffn2_ridge:R4:offline", "dataset": "libri90",
         "key": "test-clean:43", "arm": "plus_ffn2_ridge", "R": 4, "A": 4, "attention": "offline",
         "ref": "THEN SHE SUDDENLY REMARKED", "evaluation_text": "But we were mine to",
         "committed_text": "But we were mine to",
         "wer": {"edits": 5, "words": 4, "penalty": 0, "wer": 1.25},
         "committed_wer": {"edits": 5, "words": 4, "penalty": 0, "wer": 1.25}},
        {"row_id": "libri90:test-clean:0:plus_ffn2_ridge:R4:causal", "dataset": "libri90",
         "key": "test-clean:0", "arm": "plus_ffn2_ridge", "R": 4, "A": 4, "attention": "causal",
         "ref": "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "evaluation_text": "",
         "wer": {"edits": 8, "words": 8, "penalty": 0, "wer": 1.0}},
        {"row_id": "libri90:test-clean:0:raw_causal:R4:causal", "dataset": "libri90",
         "key": "test-clean:0", "arm": "raw_causal", "R": 4, "A": 4, "attention": "causal",
         "ref": "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "evaluation_text": "Mm.",
         "wer": {"edits": 8, "words": 8, "penalty": 0, "wer": 1.0}},
    ]
    old_rows_path = tmp_path / "old_rows.jsonl"
    old_rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    old_json = tmp_path / "old.json"
    old_json.write_text(json.dumps({
        "experiment_id": "exp31_causal_corp", "measurement_label": "MEASURED",
        "gate_verdict": "KILL",
        "ablation_table": [{"arm": "plus_ffn2_ridge", "R": 4, "A": 4, "attention": "offline",
                            "libri90_wer_percent": 83.33333, "status": "MEASURED"}],
    }), encoding="utf-8")
    old = step2.load_old_confounded_result(
        ["test-clean:0", "test-clean:43"], old_json=old_json, old_rows_jsonl=old_rows_path)
    # primary OASR computed on raw stored refs/transcripts
    expected_oasr = eval_contract.oasr_wer(
        ["CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "THEN SHE SUDDENLY REMARKED"],
        ["Concord to its plays and mids", "But we were mine to"])
    expected_hf = eval_contract.hf_wer(
        ["CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "THEN SHE SUDDENLY REMARKED"],
        ["Concord to its plays and mids", "But we were mine to"])
    assert old["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    assert old["scorer"] == eval_contract.OASR_SCORER_NAME
    assert old["normalizer_revision"] == eval_contract.OASR_NORMALIZER_REVISION
    assert old["oasr_wer_percent"] == pytest.approx(expected_oasr["pooled_wer_percent"])
    assert old["oasr_wer_percent"] == pytest.approx(83.333333, rel=1e-5)
    assert old["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
    assert old["oasr_wer"]["align_manifests_crosscheck"]["match"] is True
    # raw HF is secondary diagnostic on the same raw texts, not relabeled OASR
    assert old["raw_hf_wer_percent"] == pytest.approx(expected_hf["pooled_wer_percent"])
    assert old["raw_hf_wer_percent"] == pytest.approx(108.333333, rel=1e-5)
    assert old["raw_hf_wer"]["scorer"] == "hf_wer"
    assert old["raw_hf_wer"]["transform"] == "wer_default"
    assert "NOT primary OASR" in old["raw_hf_wer_note"]
    # legacy stored 83.33% is kept ONLY as legacy Whisper-proxy
    assert old["legacy_whisper_proxy_stored"]["scorer"] == "whisper_proxy"
    assert old["legacy_whisper_proxy_stored"]["libri90_wer_percent"] == pytest.approx(83.33333)
    assert old["legacy_whisper_proxy_wer_percent"] == pytest.approx(83.33333)
    assert "NOT OASR" in old["legacy_whisper_proxy_stored"]["note"]
    assert "NOT raw HF" in old["legacy_whisper_proxy_stored"]["note"]
    assert "NOT OASR" in old["old_ablation_row_note"]
    assert old["n_rows"] == 2 and old["old_ablation_row"]["libri90_wer_percent"] == 83.33333
    assert old["old_causal_R4_rows"][0]["legacy_whisper_proxy"]["wer_percent"] == pytest.approx(100.0)
    for row, ref, hyp in zip(old["rows"], ["CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS",
                                           "THEN SHE SUDDENLY REMARKED"],
                             ["Concord to its plays and mids", "But we were mine to"]):
        assert row["ref"] == ref and row["hypothesis"] == hyp and row["transcript"] == hyp
        assert row["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
        assert row["raw_hf_wer"]["scorer"] == "hf_wer"
        assert row["legacy_whisper_proxy"]["scorer"] == "whisper_proxy"
        assert row["oasr_wer"]["wer"] == pytest.approx(
            eval_contract.oasr_wer_per_utterance(ref, hyp)["wer"])
        assert row["raw_hf_wer"]["wer"] == pytest.approx(
            eval_contract.hf_wer_per_utterance(ref, hyp)["wer"])
        assert "wer" not in row
    assert old["source_artifacts"]["smoke_json"]["sha256"] == corp.sha256_file(old_json)
    assert old["source_artifacts"]["smoke_rows_jsonl"]["sha256"] == corp.sha256_file(old_rows_path)
    # missing requested key must error rather than invent metadata
    with pytest.raises(ValueError, match="missing keys"):
        step2.load_old_confounded_result(["test-clean:999"], old_json=old_json,
                                         old_rows_jsonl=old_rows_path)


def test_real_old_smoke_metadata_if_present():
    if not step2.DEFAULT_OLD_SMOKE_ROWS.exists():
        pytest.skip("old smoke rows artifact absent")
    old = step2.load_old_confounded_result(step2.DEFAULT_KEYS)
    assert old["n_rows"] == 2
    assert old["oasr_wer_percent"] == pytest.approx(83.333333, rel=1e-5)
    assert old["raw_hf_wer_percent"] == pytest.approx(108.333333, rel=1e-5)
    assert old["legacy_whisper_proxy_wer_percent"] == pytest.approx(83.33333)
    assert old["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
    assert old["raw_hf_wer"]["scorer"] == "hf_wer"
    assert [r["transcript"] for r in old["rows"]] == [
        "Concord to its plays and mids", "But we were mine to"]


# ---------------------------------------------------------------------------
# result assembly / dry-run
# ---------------------------------------------------------------------------
def _sample_rows(arm: str, hyp0: str, hyp1: str):
    refs = ["CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS", "THEN SHE SUDDENLY REMARKED"]
    hyps = [hyp0, hyp1]
    rows = []
    for i, (ref, hyp) in enumerate(zip(refs, hyps)):
        raw = _fake_offline_row(ref, hyp, legacy_edits=5, legacy_words=8 if i == 0 else 4,
                                legacy_wer=0.625 if i == 0 else 1.25,
                                key=f"test-clean:{0 if i == 0 else 43}")
        rows.append(step2.enrich_offline_row(
            raw, {"ref": ref, "dur_s": 3.5 if i == 0 else 1.9}, None,
            arm=arm, dataset="libri90", key=f"test-clean:{0 if i == 0 else 43}", R=4))
    return rows


def test_assemble_result_schema_primary_oasr_with_per_scorer_labels():
    controlled = _sample_rows("controlled_x", "concord returned to its place", "then she suddenly remarked")
    stock = _sample_rows("stock_control", "Concord returned to its place amid the tents",
                         "Then she suddenly remarked")
    old = {"oasr_wer_percent": 83.333333, "raw_hf_wer_percent": 108.333333,
           "legacy_whisper_proxy_wer_percent": 83.33333}
    result = step2.assemble_result(
        config={"dataset": "libri90", "lookahead": 4},
        controlled_arm="controlled_x", controlled_rows=controlled,
        stock_control_rows=stock, old_confounded=old,
        graph_assertions={"passed": True, "dummy": True},
        runtime={"threads": 2, "ort_version": "1.22.0"},
        error=None, whisper_normalizer_available=True,
        planned_keys=["test-clean:0", "test-clean:43"], measurement_label="MEASURED")
    assert result["experiment_id"] == step2.EXPERIMENT_ID
    assert result["measurement_label"] == "MEASURED"
    assert result["scorer"] == eval_contract.OASR_SCORER_NAME
    assert result["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    ev = result["evaluation"]
    assert ev["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    assert ev["primary_normalizer_revision"] == eval_contract.OASR_NORMALIZER_REVISION
    assert "merge_compounds=True" in ev["primary_implementation"]
    assert "primary_transform" not in ev
    assert ev["secondary_raw_hf"]["scorer"] == "hf_wer"
    assert ev["secondary_raw_hf"]["transform"] == "wer_default"
    assert ev["secondary_raw_hf"]["jiwer_version"] == eval_contract.package_version("jiwer")
    assert "NOT primary OASR" in ev["secondary_raw_hf"]["note"]
    assert ev["secondary_raw_hf_jiwer_version"] == eval_contract.package_version("jiwer")
    assert ev["legacy_scorer"] == "whisper_proxy"
    assert "NOT OASR" in ev["legacy_note"] and "NOT raw HF" in ev["legacy_note"]
    # summary primary is OASR on raw texts; raw HF and legacy proxy are separately keyed
    expected_oasr = eval_contract.oasr_wer(
        [r["ref"] for r in controlled], [r["hypothesis"] for r in controlled])
    expected_raw_hf = eval_contract.hf_wer(
        [r["ref"] for r in controlled], [r["hypothesis"] for r in controlled])
    stock_oasr = eval_contract.oasr_wer(
        [r["ref"] for r in stock], [r["hypothesis"] for r in stock])
    assert result["summary"]["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    assert result["summary"]["controlled_oasr_wer_percent"] == pytest.approx(
        expected_oasr["pooled_wer_percent"])
    assert result["summary"]["controlled_wer_percent"] == pytest.approx(
        expected_oasr["pooled_wer_percent"])
    assert result["summary"]["stock_control_oasr_wer_percent"] == pytest.approx(
        stock_oasr["pooled_wer_percent"])
    assert result["summary"]["controlled_raw_hf_wer_percent"] == pytest.approx(
        expected_raw_hf["pooled_wer_percent"])
    assert result["summary"]["old_confounded_oasr_wer_percent"] == pytest.approx(83.333333)
    assert result["summary"]["old_confounded_raw_hf_wer_percent"] == pytest.approx(108.333333)
    assert result["summary"]["controlled_legacy_whisper_proxy_wer_percent"] == pytest.approx(83.33333)
    assert result["summary"]["old_confounded_legacy_whisper_proxy_wer_percent"] == pytest.approx(83.33333)
    assert result["summary"]["complete"] is True
    assert result["controlled"]["oasr_wer"]["scorer"] == eval_contract.OASR_SCORER_NAME
    assert result["controlled"]["raw_hf_wer"]["scorer"] == "hf_wer"
    assert result["controlled"]["legacy_whisper_proxy"]["scorer"] == "whisper_proxy"
    assert "hf_wer" not in result["controlled"]
    # raw refs/hypotheses preserved verbatim
    assert result["controlled"]["rows"][0]["ref"] == "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS"
    assert result["controlled"]["rows"][0]["hypothesis"] == "concord returned to its place"
    assert result["controlled"]["rows"][1]["transcript"] == "then she suddenly remarked"
    text = json.dumps(result, allow_nan=False)
    assert "OASR" in text and "NOT OASR" in text and "NOT raw HF" in text and len(text) < 100_000


def test_dry_run_touches_no_ort_or_heavy_lock_and_writes_nothing(monkeypatch, tmp_path):
    calib_root, encoder, _ = _write_synthetic_ckpt(tmp_path, n_layers=1,
                                                   wo_methods=("identity",), ffn2_layers=())
    plan = step2.build_fold_plan(calib_root, 4, encoder_sha256=corp.sha256_file(encoder),
                                 n_layers=1)
    out = tmp_path / "out.json"
    fake_old = {"oasr_wer_percent": 83.333333, "raw_hf_wer_percent": 108.333333,
                "legacy_whisper_proxy_wer_percent": 83.33333}
    monkeypatch.setattr(step2, "build_fold_plan", lambda *a, **k: plan)
    monkeypatch.setattr(step2, "load_old_confounded_result", lambda *a, **k: fake_old)
    monkeypatch.setattr(step2, "load_eval_items", lambda ds, ks: [{"key": k, "ref": "r"} for k in ks])
    monkeypatch.setattr(step2, "disk_preflight", lambda *a, **k: {"passed": True, "free_gb": 3.0})

    def _boom(*a, **k):
        raise AssertionError("ORT/HeavyLock touched in dry-run")

    monkeypatch.setattr(step2.corp, "HeavyLock", _boom)
    monkeypatch.setattr(step2, "_one_encoder_session", _boom)
    rc = step2.main([
        "--dry-run", "--encoder", str(encoder), "--calib-root", str(calib_root),
        "--out", str(out), "--old-smoke-json", str(tmp_path / "missing.json"),
        "--old-smoke-rows", str(tmp_path / "missing.jsonl"),
    ])
    assert rc == 0 and not out.exists()


def test_dry_run_disk_failure_returns_nonzero_without_writing(monkeypatch, tmp_path):
    calib_root, encoder, _ = _write_synthetic_ckpt(tmp_path, n_layers=1,
                                                   wo_methods=("identity",), ffn2_layers=())
    plan = step2.build_fold_plan(calib_root, 4, encoder_sha256=corp.sha256_file(encoder),
                                 n_layers=1)
    out = tmp_path / "out_fail.json"
    monkeypatch.setattr(step2, "build_fold_plan", lambda *a, **k: plan)
    monkeypatch.setattr(step2, "load_old_confounded_result", lambda *a, **k: {})
    monkeypatch.setattr(step2, "load_eval_items", lambda ds, ks: [])
    monkeypatch.setattr(step2, "disk_preflight", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("disk preflight failed")))

    def _boom(*a, **k):
        raise AssertionError("HeavyLock touched after disk failure")

    monkeypatch.setattr(step2.corp, "HeavyLock", _boom)
    rc = step2.main(["--dry-run", "--encoder", str(encoder), "--calib-root", str(calib_root),
                     "--out", str(out), "--old-smoke-json", str(tmp_path / "x.json"),
                     "--old-smoke-rows", str(tmp_path / "x.jsonl")])
    assert rc == 1 and not out.exists()


def test_cli_rejects_non_two_threads_and_low_disk_floor(tmp_path):
    # run() validates constraints before touching files/ORT; dry-run keeps it light
    enc = tmp_path / "e.onnx"
    enc.write_bytes(b"x")
    args = step2.parse_args(["--dry-run", "--encoder", str(enc), "--threads", "3",
                             "--calib-root", str(tmp_path), "--out", str(tmp_path / "o.json")])
    assert step2.run(args) == 1
    args = step2.parse_args(["--dry-run", "--encoder", str(enc), "--min-free-gb", "1.5",
                             "--calib-root", str(tmp_path), "--out", str(tmp_path / "o.json")])
    assert step2.run(args) == 1
    assert not (tmp_path / "o.json").exists()


# ---------------------------------------------------------------------------
# real saved R4 fold metadata (pure; skip if checkpoint was removed)
# ---------------------------------------------------------------------------
def test_real_r4_fold_plan_metadata_if_present():
    layers_path = step2.DEFAULT_CALIB_ROOT / "R4" / "layers.jsonl"
    if not layers_path.exists():
        pytest.skip("saved R4 checkpoint absent")
    enc_sha = corp.sha256_file(step2.DEFAULT_ENCODER) if step2.DEFAULT_ENCODER.exists() else None
    plan = step2.build_fold_plan(step2.DEFAULT_CALIB_ROOT, 4, encoder_sha256=enc_sha)
    assert plan["n_layers"] == 24 and plan["complete"] is True
    assert plan["run_signature"]["content"]["lookahead"] == 4
    assert plan["counts"]["n_wo_folds"] == 24
    assert plan["counts"]["n_ffn2_folds"] == 3
    assert plan["counts"]["ffn2_applied_layers"] == [4, 5, 18]
    assert all(e["dwconv_saved"]["hash_match"] and not e["dwconv_saved"]["applied"]
               for e in plan["layers"])
    assert all(e["wo"]["applied"] and e["wo"]["matrix_sha256"] for e in plan["layers"])
    assert len(json.dumps(plan)) < 100_000


def test_run_deletes_each_encoder_model_exactly_once():
    # Regression for the post-evaluation UnboundLocalError: the context manager is
    # followed by one cleanup deletion, with no second deletion inside its body.
    source = inspect.getsource(step2.run)
    assert source.count("del model\n") == 1
    assert source.count("del stock_model\n") == 1
