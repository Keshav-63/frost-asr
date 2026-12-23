"""Pure tests for Exp 1.3C post-softmax PC-Softmax ONNX graph transform + adapter plumbing.

No ONNX Runtime, real-model inference, heavy_eval.lock, network, or dataset I/O.
The numeric graph test uses onnx.reference on a tiny synthetic float32 attention model.
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp13_pc_softmax_probe as pc  # noqa: E402
from experiments import exp13c_pc_softmax_graph as g  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny synthetic attention model mirroring the real exported subgraph naming
# ---------------------------------------------------------------------------
def _make_attention_model(*, layers=(0,), mask=False, opset=17, softmax_axis=-1,
                          scores_shape=(1, 8, 3, 20), value_shape=(1, 8, 20, 128),
                          wrong_transpose_perm=False, extra_mm2_consumer=False,
                          mm2_output_graph_output=False, omit_scores_vi=False,
                          omit_reshape_vi=False):
    from onnx import TensorProto, helper, numpy_helper

    q = int(scores_shape[2])
    k = int(scores_shape[3])
    dh = int(value_shape[-1])
    nodes = []
    inits = []
    vis = []
    inputs = []
    outputs = []
    for layer in layers:
        p = f"/layers.{layer}/self_attn/"
        scores = f"scores_{layer}"
        value = f"value_{layer}"
        inputs.append(helper.make_tensor_value_info(scores, TensorProto.FLOAT, list(scores_shape)))
        inputs.append(helper.make_tensor_value_info(value, TensorProto.FLOAT, list(value_shape)))
        if mask:
            mask_name = f"mask_{layer}"
            inputs.append(helper.make_tensor_value_info(mask_name, TensorProto.BOOL, [1, 1, q, k]))

        zero_relpos = numpy_helper.from_array(np.zeros(scores_shape, dtype=np.float32), f"relpos_zero_{layer}")
        scale = numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), f"scale_{layer}")
        reshape_shape = numpy_helper.from_array(np.asarray([1, q, 8 * dh], dtype=np.int64), f"reshape_shape_{layer}")
        inits += [zero_relpos, scale, reshape_shape]
        add_out = p + "Add_2_output_0"
        div_out = p + "Div_output_0"
        softmax_out = p + "Softmax_output_0"
        mm2_out = p + "MatMul_2_output_0"
        tr_out = p + "Transpose_6_output_0"
        rs_out = p + "Reshape_8_output_0"
        nodes.append(helper.make_node("Add", [scores, zero_relpos.name], [add_out], name=p + "Add_2"))
        nodes.append(helper.make_node("Div", [add_out, scale.name], [div_out], name=p + "Div"))
        if not omit_scores_vi:
            vis.append(helper.make_tensor_value_info(div_out, TensorProto.FLOAT, list(scores_shape)))
        if mask:
            mask_name = f"mask_{layer}"
            fill = p + "Constant_fill_output_0"
            zero_prob = p + "Constant_zero_output_0"
            fill_node = p + "Constant_fill"
            zero_node = p + "Constant_zero"
            nodes.append(helper.make_node(
                "Constant", [], [fill], name=fill_node,
                value=numpy_helper.from_array(np.asarray(-10000.0, dtype=np.float32), "fill_value")))
            nodes.append(helper.make_node(
                "Constant", [], [zero_prob], name=zero_node,
                value=numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), "zero_prob_value")))
            where_out = p + "Where_output_0"
            nodes.append(helper.make_node("Where", [mask_name, fill, div_out], [where_out], name=p + "Where"))
            softmax_in = where_out
        else:
            softmax_in = div_out
        nodes.append(helper.make_node("Softmax", [softmax_in], [softmax_out],
                                      name=p + "Softmax", axis=softmax_axis))
        if mask:
            where1_out = p + "Where_1_output_0"
            nodes.append(helper.make_node("Where", [mask_name, zero_prob, softmax_out], [where1_out],
                                          name=p + "Where_1"))
            prob = where1_out
        else:
            prob = softmax_out
        nodes.append(helper.make_node("MatMul", [prob, value], [mm2_out], name=p + "MatMul_2"))
        if mm2_output_graph_output:
            outputs.append(helper.make_tensor_value_info(mm2_out, TensorProto.FLOAT, [1, 8, q, dh]))
        if extra_mm2_consumer:
            extra = p + "Extra_consumer_output_0"
            nodes.append(helper.make_node("Identity", [mm2_out], [extra], name=p + "Extra_consumer"))
            outputs.append(helper.make_tensor_value_info(extra, TensorProto.FLOAT, [1, 8, q, dh]))
        perm = [0, 1, 2, 3] if wrong_transpose_perm else [0, 2, 1, 3]
        nodes.append(helper.make_node("Transpose", [mm2_out], [tr_out], name=p + "Transpose_6", perm=perm))
        nodes.append(helper.make_node("Reshape", [tr_out, reshape_shape.name], [rs_out], name=p + "Reshape_8"))
        if not omit_reshape_vi:
            vis.append(helper.make_tensor_value_info(rs_out, TensorProto.FLOAT, [1, q, 8 * dh]))
        outputs.append(helper.make_tensor_value_info(rs_out, TensorProto.FLOAT,
                                                      None if omit_reshape_vi else [1, q, 8 * dh]))
    graph = helper.make_graph(nodes, "synthetic_exp13c_attention", inputs, outputs,
                              initializer=inits, value_info=vis)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", int(opset))])
    model.ir_version = 8
    return model


def _score_value(seed=20261223, *, b=1, h=8, q=3, k=20, dh=128):
    rng = np.random.default_rng(seed)
    scores = rng.normal(0.0, 2.0, size=(b, h, q, k)).astype(np.float32)
    values = rng.normal(0.0, 1.0, size=(b, h, k, dh)).astype(np.float32)
    return scores, values


def _run_reference(model, feeds, output_name):
    from onnx.reference import ReferenceEvaluator

    sess = ReferenceEvaluator(model)
    return np.asarray(sess.run([output_name], feeds)[0])


def _to_head_layout(flat_out, *, q=3, h=8, dh=128):
    # Reshape_8 output [1,Q,H*Dh] -> [1,Q,H,Dh] -> Transpose_6 inverse [0,2,1,3] -> [1,H,Q,Dh]
    x = np.asarray(flat_out).reshape(1, q, h, dh)
    return np.transpose(x, (0, 2, 1, 3))


class TestPostSoftmaxFormula(unittest.TestCase):
    def test_constants_match_probe(self):
        self.assertEqual(g.TRIM_FRACTION, pc.TRIM_FRACTION)
        self.assertEqual(g.SIGMA_SCALE, pc.SIGMA_SCALE)
        self.assertEqual(g.SIGMA_CAP, pc.SIGMA_CAP)
        self.assertEqual(g.REFERENCE_FUTURE, pc.REFERENCE_FUTURE)
        self.assertEqual(g.ACTIVE_FUTURE, pc.ACTIVE_FUTURE)
        self.assertEqual(g.LATE_LAYERS, tuple(range(18, 24)))

    def test_post_softmax_matches_probe_pc_attention_v0_and_mean_field(self):
        rng = np.random.default_rng(7)
        scores = rng.normal(0.0, 2.0, size=(2, 2, 3, 20))
        values = rng.normal(0.0, 1.0, size=(2, 2, 20, 5))
        missing_future = 18
        for mean_field in (False, True):
            result = g.pc_post_softmax_attention(
                scores, values, missing_future=missing_future, mean_field=mean_field)
            self.assertEqual(result["m"], 18)
            self.assertEqual(result["T_ref"], 38)
            for b in range(2):
                for h in range(2):
                    for qidx in range(3):
                        ref = pc.pc_attention(
                            scores[b, h, qidx], values[b, h], T_ref=20 + missing_future,
                            mean_field=mean_field)
                        stats = pc.background_stats(scores[b, h, qidx], T_ref=20 + missing_future)
                        self.assertAlmostEqual(result["mu_bg"][b, h, qidx, 0], stats["mu_bg"], places=12)
                        self.assertAlmostEqual(result["sigma_bg"][b, h, qidx, 0], stats["sigma_bg"], places=12)
                        self.assertAlmostEqual(result["weight"][b, h, qidx, 0], stats["weight"], places=12)
                        self.assertAlmostEqual(result["active_sum"][b, h, qidx, 0], ref["active_exp_sum"], places=12)
                        np.testing.assert_allclose(result["out"][b, h, qidx], ref["plain_probabilities"] @ values[b, h],
                                                   rtol=0, atol=1e-12)
                        np.testing.assert_allclose(result["pc_out"][b, h, qidx], ref["context"],
                                                   rtol=0, atol=1e-12)
                        # post-softmax identity: context = out/(1+r) + [mf] r/(1+r)*v_bg_mean
                        rel = stats["weight"] / ref["active_exp_sum"]
                        self.assertAlmostEqual(result["relative_mass"][b, h, qidx, 0], rel, places=12)
                        self.assertAlmostEqual(result["scale"][b, h, qidx, 0], 1.0 / (1.0 + rel), places=12)
                        expected = result["out"][b, h, qidx] / (1.0 + rel)
                        if mean_field:
                            expected = expected + (rel / (1.0 + rel)) * values[b, h].mean(axis=0)
                        np.testing.assert_allclose(result["pc_out"][b, h, qidx], expected, rtol=0, atol=1e-12)

    def test_relative_mass_reconciliation_and_shorthand_warning(self):
        # Non-uniform scores => active_sum != 1 and out != mean(values); literal D=weight is NOT pc_attention.
        logits = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        values = np.asarray([[0.0], [2.0], [4.0]])
        ref = pc.pc_attention(logits, values, T_ref=4, mean_field=True)
        weight = ref["weight"]
        relative = weight / ref["active_exp_sum"]
        self.assertGreater(abs(relative - weight), 0.1)
        out = ref["plain_probabilities"] @ values
        v_bg = values.mean(axis=0)
        exact = out / (1.0 + relative) + (relative / (1.0 + relative)) * v_bg
        literal_weight = out / (1.0 + weight) + (weight / (1.0 + weight)) * v_bg
        np.testing.assert_allclose(exact, ref["context"], rtol=0, atol=1e-14)
        self.assertGreater(float(np.max(np.abs(literal_weight - ref["context"]))), 0.05)
        post = g.pc_post_softmax_attention(logits.reshape(1, 1, 1, 3), values.reshape(1, 1, 3, 1),
                                           T_ref=4, mean_field=True)
        np.testing.assert_allclose(post["pc_out"][0, 0, 0, 0], ref["context"], rtol=0, atol=1e-14)
        self.assertAlmostEqual(float(post["relative_mass"][0, 0, 0, 0]), relative, places=14)

    def test_m_zero_and_disabled_are_exact_plain_attention(self):
        scores = np.asarray([[[[-2.0, 0.5, 0.25, 3.0], [1.0, 1.0, 1.0, 1.0]]]])
        values = np.arange(4 * 3, dtype=np.float64).reshape(4, 3)
        plain = g.pc_post_softmax_attention(scores, values, T_ref=4, mean_field=True)
        self.assertEqual(plain["m"], 0)
        self.assertIsNone(plain["b_pc"])
        self.assertTrue(np.all(plain["weight"] == 0.0))
        np.testing.assert_array_equal(plain["pc_out"], plain["out"])
        disabled = g.pc_post_softmax_attention(scores, values, missing_future=18, mean_field=True, enabled=False)
        self.assertEqual(disabled["m"], 18)
        np.testing.assert_array_equal(disabled["pc_out"], disabled["out"])
        np.testing.assert_array_equal(plain["pc_out"], disabled["out"])
        with self.assertRaises(ValueError):
            g.pc_post_softmax_attention(np.asarray([[0.0, np.nan]]), np.zeros((2, 1)))
        with self.assertRaises(ValueError):
            g.pc_post_softmax_attention(np.zeros((2, 4)), np.zeros((3, 1)))

    def test_graph_feeds_contract_and_layer_selection(self):
        feeds = g.pc_graph_feeds(enabled=True, T_ref=38)
        self.assertEqual(set(feeds), set(g.PC_GRAPH_INPUTS))
        self.assertEqual(feeds[g.PC_ENABLE_INPUT].dtype, np.bool_)
        self.assertEqual(feeds[g.PC_ENABLE_INPUT].shape, ())
        self.assertTrue(bool(feeds[g.PC_ENABLE_INPUT]))
        self.assertEqual(feeds[g.PC_T_REF_INPUT].dtype, np.int64)
        self.assertEqual(feeds[g.PC_T_REF_INPUT].shape, ())
        self.assertEqual(int(feeds[g.PC_T_REF_INPUT]), 38)
        with self.assertRaises(ValueError):
            g.pc_graph_feeds(enabled=True, T_ref=-1)
        self.assertEqual(g._normalize_layers(None), g.LATE_LAYERS)
        self.assertEqual(g._normalize_layers("all"), g.ALL_LAYERS)
        self.assertEqual(g._normalize_layers([23, 18, 18]), (18, 23))
        with self.assertRaises(ValueError):
            g._normalize_layers([])
        with self.assertRaises(ValueError):
            g._normalize_layers([24])


class TestAuditAndBlocked(unittest.TestCase):
    def test_audit_identifies_real_softmax_shapes_and_multihead_reshape(self):
        model = _make_attention_model(layers=(0,))
        report = g.audit_pc_softmax_graph(model, layers=[0])
        self.assertEqual(report["status"], "SUPPORTED")
        self.assertEqual(report["opset"], 17)
        detail = report["layer_details"]["0"]
        self.assertEqual(detail["status"], "SUPPORTED")
        self.assertEqual(detail["pattern"], "nomask")
        self.assertFalse(detail["mask_guarded"])
        self.assertEqual(detail["softmax"]["name"], "/layers.0/self_attn/Softmax")
        self.assertEqual(detail["softmax"]["axis"], -1)
        self.assertEqual(detail["softmax"]["input"], "/layers.0/self_attn/Div_output_0")
        self.assertEqual(detail["softmax"]["output"], "/layers.0/self_attn/Softmax_output_0")
        self.assertEqual(detail["softmax"]["input_info"]["shape"], [1, 8, 3, 20])
        self.assertEqual(detail["scores"]["source_info"]["rank"], 4)
        self.assertEqual(detail["value"]["tensor"], "value_0")
        self.assertEqual(detail["value"]["info"]["shape"], [1, 8, 20, 128])
        self.assertEqual(detail["output_layout"]["transpose"], "/layers.0/self_attn/Transpose_6")
        self.assertEqual(detail["output_layout"]["perm"], [0, 2, 1, 3])
        self.assertEqual(detail["output_layout"]["reshape"], "/layers.0/self_attn/Reshape_8")
        self.assertEqual(detail["output_layout"]["reshape_output_info"]["shape"], [1, 3, 1024])
        self.assertEqual(detail["multi_head"]["heads"], 8)
        self.assertEqual(detail["multi_head"]["head_dim"], 128)

    def test_mask_graph_audit_is_guarded_and_records_fill_constants(self):
        model = _make_attention_model(layers=(0,), mask=True)
        report = g.audit_pc_softmax_graph(model, layers=[0])
        self.assertEqual(report["status"], "SUPPORTED")
        detail = report["layer_details"]["0"]
        self.assertEqual(detail["pattern"], "mask_guarded")
        self.assertTrue(detail["mask_guarded"])
        self.assertEqual(detail["mask_tensors"], ["mask_0"])
        self.assertEqual(detail["mask"]["fill_value"], -10000.0)
        self.assertEqual(detail["mask"]["post_fill_value"], 0.0)
        self.assertTrue(any("partial_mask_rows" in x for x in report["blocked_modes"]))

    def test_blocked_cases_raise_without_faking(self):
        cases = [
            (_make_attention_model(layers=(0,), softmax_axis=1), "axis"),
            (_make_attention_model(layers=(0,), opset=12), "opset"),
            (_make_attention_model(layers=(0,), omit_scores_vi=True), "rank 4"),
            (_make_attention_model(layers=(0,), value_shape=(1, 20, 128)), "rank 4"),
            (_make_attention_model(layers=(0,), wrong_transpose_perm=True), "perm=[0,2,1,3]"),
            (_make_attention_model(layers=(0,), extra_mm2_consumer=True), "exactly one consumer"),
            (_make_attention_model(layers=(0,), mm2_output_graph_output=True), "graph output"),
            (_make_attention_model(layers=(0,), omit_reshape_vi=True), "rank 3"),
        ]
        for model, needle in cases:
            with self.subTest(needle=needle):
                report = g.audit_pc_softmax_graph(model, layers=[0])
                self.assertEqual(report["status"], "BLOCKED")
                self.assertIn(needle, report["layer_details"]["0"]["reason"])
                with self.assertRaises(g.PCSoftmaxGraphBlocked) as ctx:
                    g.apply_pc_softmax_graph(model, layers=[0], check=False)
                self.assertIn(needle, str(ctx.exception))
                # transform must not have mutated the blocked model
                self.assertFalse(any(i.name == g.PC_ENABLE_INPUT for i in model.graph.input))
        # missing Softmax entirely
        model = _make_attention_model(layers=(0,))
        del model.graph.node[:]
        report = g.audit_pc_softmax_graph(model, layers=[0])
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("Softmax", report["layer_details"]["0"]["reason"])
        with self.assertRaises(g.PCSoftmaxGraphBlocked):
            g.apply_pc_softmax_graph(model, layers=[0], check=False)


class TestGraphTransformWiring(unittest.TestCase):
    def test_nomask_transform_inserts_nodes_and_rewires_matmul2_consumer(self):
        model = _make_attention_model(layers=(0,))
        original_outputs = [o.name for o in model.graph.output]
        original_nodes = len(model.graph.node)
        g.apply_pc_softmax_graph(model, layers=[0], mean_field=False, check=True)

        inputs = {i.name: i for i in model.graph.input}
        self.assertIn(g.PC_ENABLE_INPUT, inputs)
        self.assertIn(g.PC_T_REF_INPUT, inputs)
        from onnx import TensorProto

        self.assertEqual(inputs[g.PC_ENABLE_INPUT].type.tensor_type.elem_type, TensorProto.BOOL)
        self.assertEqual(inputs[g.PC_T_REF_INPUT].type.tensor_type.elem_type, TensorProto.INT64)
        self.assertEqual(list(inputs[g.PC_T_REF_INPUT].type.tensor_type.shape.dim), [])
        self.assertEqual([o.name for o in model.graph.output], original_outputs)

        by_name = {n.name: n for n in model.graph.node}
        by_out = {}
        for n in model.graph.node:
            for o in n.output:
                if o:
                    by_out[o] = n

        # Softmax / MatMul_2 are untouched; MatMul_2 output now feeds the gated output.
        soft = by_name["/layers.0/self_attn/Softmax"]
        self.assertEqual(list(soft.input), ["/layers.0/self_attn/Div_output_0"])
        mm2 = by_name["/layers.0/self_attn/MatMul_2"]
        self.assertEqual(list(mm2.input), ["/layers.0/self_attn/Softmax_output_0", "value_0"])
        tr = by_name["/layers.0/self_attn/Transpose_6"]
        self.assertEqual(list(tr.input), ["exp13c/pc/l0/pc_out"])
        gated = by_out["exp13c/pc/l0/pc_out"]
        self.assertEqual(gated.op_type, "Where")
        self.assertEqual(list(gated.input)[2], "/layers.0/self_attn/MatMul_2_output_0")
        self.assertEqual(list(gated.input)[0], "exp13c/pc/l0/active_enable_m")

        # TopK trims the *smallest* W_act - floor(0.15*W_act) logits from the Softmax input scores.
        topk = by_out["exp13c/pc/l0/topk_vals"]
        self.assertEqual(topk.op_type, "TopK")
        self.assertEqual(list(topk.input)[0], "/layers.0/self_attn/Div_output_0")
        attrs = {a.name: a for a in topk.attribute}
        self.assertEqual(attrs["axis"].i, 3)
        self.assertEqual(attrs["largest"].i, 0)
        self.assertEqual(attrs["sorted"].i, 0)
        self.assertEqual(list(topk.input)[1], "exp13c/pc/l0/k_keep_1d")

        # r = weight / active_sum, active_sum = ReduceSum(exp(scores - s_max)).
        rel = by_out["exp13c/pc/l0/rel_mass"]
        self.assertEqual(rel.op_type, "Div")
        self.assertEqual(list(rel.input), ["exp13c/pc/l0/weight", "exp13c/pc/l0/active_sum"])
        active_sum = by_out["exp13c/pc/l0/active_sum"]
        self.assertEqual(active_sum.op_type, "ReduceSum")
        self.assertEqual(list(active_sum.input), ["exp13c/pc/l0/exp_scores", "exp13c/pc/const/axes_last"])
        exp_scores = by_out["exp13c/pc/l0/exp_scores"]
        self.assertEqual(exp_scores.op_type, "Exp")
        self.assertEqual(list(exp_scores.input), ["exp13c/pc/l0/scores_centered"])
        self.assertEqual(list(by_out["exp13c/pc/l0/scores_centered"].input),
                         ["/layers.0/self_attn/Div_output_0", "exp13c/pc/l0/s_max"])
        weight = by_out["exp13c/pc/l0/weight"]
        self.assertEqual(weight.op_type, "Where")
        self.assertEqual(list(weight.input)[0], "exp13c/pc/l0/m_pos")
        self.assertEqual(list(weight.input)[1], "exp13c/pc/l0/weight_raw")
        self.assertEqual(by_out["exp13c/pc/l0/weight_raw"].op_type, "Exp")
        self.assertEqual(list(by_out["exp13c/pc/l0/weight_raw"].input), ["exp13c/pc/l0/exp_arg"])
        self.assertEqual(list(by_out["exp13c/pc/l0/exp_arg"].input), ["exp13c/pc/l0/b_pc", "exp13c/pc/l0/s_max"])
        self.assertEqual(by_out["exp13c/pc/l0/scale"].op_type, "Div")
        self.assertEqual(list(by_out["exp13c/pc/l0/scale"].input), ["exp13c/pc/const/one", "exp13c/pc/l0/one_plus_r"])
        self.assertEqual(list(by_out["exp13c/pc/l0/pc_out"].input)[1], "exp13c/pc/l0/scaled_out")
        self.assertEqual(list(by_out["exp13c/pc/l0/scaled_out"].input),
                         ["/layers.0/self_attn/MatMul_2_output_0", "exp13c/pc/l0/scale"])

        # v0 has no mean-field value reduction.
        self.assertNotIn("exp13c/pc/l0/v_bg_mean", by_out)
        self.assertNotIn("exp13c/pc/l0/bias", by_out)
        self.assertGreater(len(model.graph.node), original_nodes)
        meta = {m.key: m.value for m in model.metadata_props}
        self.assertIn("frost.exp13c.pc_softmax", meta)
        self.assertIn('"layers": [0]', meta["frost.exp13c.pc_softmax"])
        # Applying a second time is refused.
        with self.assertRaises(RuntimeError):
            g.apply_pc_softmax_graph(model, layers=[0], check=False)

    def test_mean_field_transform_uses_reducemean_over_value_key_axis(self):
        model = _make_attention_model(layers=(0,))
        g.apply_pc_softmax_graph(model, layers=[0], mean_field=True, check=True)
        by_out = {o: n for n in model.graph.node for o in n.output if o}
        vbg = by_out["exp13c/pc/l0/v_bg_mean"]
        self.assertEqual(vbg.op_type, "ReduceMean")
        self.assertEqual(list(vbg.input), ["value_0"])
        attrs = {a.name: a for a in vbg.attribute}
        self.assertEqual(list(attrs["axes"].ints), [2])
        self.assertEqual(attrs["keepdims"].i, 1)
        bg_term = by_out["exp13c/pc/l0/bg_term"]
        self.assertEqual(bg_term.op_type, "Mul")
        self.assertEqual(list(bg_term.input), ["exp13c/pc/l0/v_bg_mean", "exp13c/pc/l0/bias"])
        bias = by_out["exp13c/pc/l0/bias"]
        self.assertEqual(bias.op_type, "Div")
        self.assertEqual(list(bias.input), ["exp13c/pc/l0/rel_mass", "exp13c/pc/l0/one_plus_r"])
        transformed = by_out["exp13c/pc/l0/transformed"]
        self.assertEqual(transformed.op_type, "Add")
        self.assertEqual(list(transformed.input), ["exp13c/pc/l0/scaled_out", "exp13c/pc/l0/bg_term"])
        gated = by_out["exp13c/pc/l0/pc_out"]
        self.assertEqual(list(gated.input)[1], "exp13c/pc/l0/transformed")

    def test_layer_subset_leaves_other_layer_untouched(self):
        model = _make_attention_model(layers=(0, 1))
        g.apply_pc_softmax_graph(model, layers=[1], mean_field=False, check=True)
        names = {n.name for n in model.graph.node}
        self.assertFalse(any(n.startswith("exp13c/pc/l0/") for n in names))
        self.assertTrue(any(n.startswith("exp13c/pc/l1/") for n in names))
        by_name = {n.name: n for n in model.graph.node}
        self.assertEqual(list(by_name["/layers.0/self_attn/Transpose_6"].input),
                         ["/layers.0/self_attn/MatMul_2_output_0"])
        self.assertEqual(list(by_name["/layers.1/self_attn/Transpose_6"].input),
                         ["exp13c/pc/l1/pc_out"])
        meta = {m.key: m.value for m in model.metadata_props}
        self.assertIn('"layers": [1]', meta["frost.exp13c.pc_softmax"])


class TestGraphNumericReference(unittest.TestCase):
    def _check_numeric(self, *, mean_field):
        model = _make_attention_model(layers=(0,))
        baseline = copy.deepcopy(model)
        g.apply_pc_softmax_graph(model, layers=[0], mean_field=mean_field, check=True)
        scores, values = _score_value(seed=11 if not mean_field else 13)
        q, k, h, dh = 3, 20, 8, 128
        out_name = "/layers.0/self_attn/Reshape_8_output_0"
        base_out = _run_reference(baseline, {"scores_0": scores, "value_0": values}, out_name)
        feeds = {"scores_0": scores, "value_0": values,
                 g.PC_ENABLE_INPUT: np.asarray(True, dtype=np.bool_),
                 g.PC_T_REF_INPUT: np.asarray(k + 18, dtype=np.int64)}
        graph_out = _run_reference(model, feeds, out_name)
        graph_heads = _to_head_layout(graph_out, q=q, h=h, dh=dh)
        ref = g.pc_post_softmax_attention(scores, values, missing_future=18, mean_field=mean_field)
        np.testing.assert_allclose(graph_heads, ref["pc_out"], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(_to_head_layout(base_out, q=q, h=h, dh=dh), ref["out"], rtol=1e-6, atol=1e-6)

        # Exact-off bypass selects the original MatMul_2 output tensor.
        off_feeds = dict(feeds)
        off_feeds[g.PC_ENABLE_INPUT] = np.asarray(False, dtype=np.bool_)
        off_out = _run_reference(model, off_feeds, out_name)
        np.testing.assert_array_equal(off_out, base_out)

        # m=0 (T_ref == W_act) is also an exact no-op.
        zero_feeds = dict(feeds)
        zero_feeds[g.PC_T_REF_INPUT] = np.asarray(k, dtype=np.int64)
        zero_out = _run_reference(model, zero_feeds, out_name)
        np.testing.assert_array_equal(zero_out, base_out)
        return model, feeds, base_out, ref, out_name

    def test_nomask_v0_graph_matches_numpy_pc_softmax(self):
        self._check_numeric(mean_field=False)

    def test_nomask_mean_field_graph_matches_numpy_pc_softmax(self):
        self._check_numeric(mean_field=True)

    def test_mask_graph_guard_bypasses_any_true_mask_and_matches_when_all_false(self):
        model = _make_attention_model(layers=(0,), mask=True)
        baseline = copy.deepcopy(model)
        g.apply_pc_softmax_graph(model, layers=[0], mean_field=True, check=True)
        by_out = {o: n for n in model.graph.node for o in n.output if o}
        self.assertEqual(by_out["exp13c/pc/l0/mask_ok"].op_type, "Not")
        self.assertEqual(by_out["exp13c/pc/l0/active"].op_type, "And")
        self.assertEqual(by_out["exp13c/pc/l0/pc_out"].op_type, "Where")
        self.assertEqual(list(by_out["exp13c/pc/l0/pc_out"].input)[0], "exp13c/pc/l0/active")

        scores, values = _score_value(seed=17, q=3, k=20)
        mask_false = np.zeros((1, 1, 3, 20), dtype=np.bool_)
        out_name = "/layers.0/self_attn/Reshape_8_output_0"
        feeds_false = {"scores_0": scores, "value_0": values, "mask_0": mask_false,
                       g.PC_ENABLE_INPUT: np.asarray(True, dtype=np.bool_),
                       g.PC_T_REF_INPUT: np.asarray(20 + 18, dtype=np.int64)}
        graph_false = _run_reference(model, feeds_false, out_name)
        ref = g.pc_post_softmax_attention(scores, values, missing_future=18, mean_field=True)
        np.testing.assert_allclose(_to_head_layout(graph_false), ref["pc_out"], rtol=2e-5, atol=2e-5)

        # Any True mask entry makes the transformed graph equal the untouched baseline exactly.
        mask_true = mask_false.copy()
        mask_true[0, 0, 1, 19] = True
        base_true = _run_reference(baseline, {"scores_0": scores, "value_0": values, "mask_0": mask_true}, out_name)
        feeds_true = dict(feeds_false)
        feeds_true["mask_0"] = mask_true
        graph_true = _run_reference(model, feeds_true, out_name)
        np.testing.assert_array_equal(graph_true, base_true)


class TestAdapterPlumbing(unittest.TestCase):
    def test_factory_is_callable_and_validates_before_heavy_work(self):
        ex = g.create_executor()
        self.assertIsInstance(ex, g.PCSoftmaxExecutor)
        self.assertTrue(callable(ex))
        self.assertEqual(ex.layers, g.LATE_LAYERS)
        hook_v0 = pc.PCSoftmaxHook("v0")
        hook_mf = pc.PCSoftmaxHook("mean_field")
        with self.assertRaises(ValueError):
            ex(target="bogus", variant="v0", hook=hook_v0)
        with self.assertRaises(ValueError):
            ex(target="q8a6", variant="v0", hook=hook_mf)
        with self.assertRaises(ValueError):
            ex(target="q8a6", variant="nope", hook=hook_v0)
        with self.assertRaises(ValueError):
            ex(target="q8a6", variant="v0", hook=SimpleNamespace(variant="v0"))
        ex2 = g.create_executor(layers=[19, 20], include_u24_guard=False, threads=1)
        self.assertEqual(ex2.layers, (19, 20))
        self.assertFalse(ex2.include_u24_guard)
        with self.assertRaises(ValueError):
            g.create_executor(layers=[24])
        with self.assertRaises(ValueError):
            g.create_executor(threads=0)

    def test_pc_feed_session_hides_scalar_inputs_and_injects_per_attn_mask(self):
        class FakeSession:
            def __init__(self):
                self.calls = []
                self._inputs = [SimpleNamespace(name="audio_signal"), SimpleNamespace(name="attn_mask"),
                                SimpleNamespace(name=g.PC_ENABLE_INPUT), SimpleNamespace(name=g.PC_T_REF_INPUT)]

            def get_inputs(self):
                return list(self._inputs)

            def run(self, output_names, feeds):
                self.calls.append((output_names, dict(feeds)))
                return ["sentinel"]

        fake = FakeSession()
        cfg = g.PCScalarFeedConfig(enabled=True, missing_future=18)
        proxy = g.PCFeedSession(fake, cfg)
        self.assertEqual([i.name for i in proxy.get_inputs()], ["audio_signal", "attn_mask"])
        raw = {"attn_mask": np.zeros((1, 1, 6, 20), dtype=np.bool_), "audio_signal": np.zeros((1, 128, 1))}
        out = proxy.run(None, raw)
        self.assertEqual(out, ["sentinel"])
        sent = fake.calls[-1][1]
        self.assertEqual(sent[g.PC_ENABLE_INPUT].dtype, np.bool_)
        self.assertEqual(sent[g.PC_ENABLE_INPUT].shape, ())
        self.assertTrue(bool(sent[g.PC_ENABLE_INPUT]))
        self.assertEqual(sent[g.PC_T_REF_INPUT].dtype, np.int64)
        self.assertEqual(int(sent[g.PC_T_REF_INPUT]), 38)  # T_total 20 + missing_future 18
        self.assertNotIn(g.PC_ENABLE_INPUT, raw)  # raw feeds are not mutated

        cfg.configure(enabled=False, missing_future=0)
        proxy.run(None, raw)
        sent = fake.calls[-1][1]
        self.assertFalse(bool(sent[g.PC_ENABLE_INPUT]))
        self.assertEqual(int(sent[g.PC_T_REF_INPUT]), 20)

        cfg.configure(enabled=False, missing_future=6)
        proxy.run(None, {"attn_mask": np.zeros((1, 1, 2, 14), dtype=np.bool_)})
        self.assertEqual(int(fake.calls[-1][1][g.PC_T_REF_INPUT]), 20)

        with self.assertRaises(RuntimeError):
            proxy.run(None, {"audio_signal": raw["audio_signal"]})
        with self.assertRaises(RuntimeError):
            proxy.run(None, {"attn_mask": np.zeros((1, 6, 20), dtype=np.bool_)})
        with self.assertRaises(ValueError):
            cfg.configure(enabled=True, missing_future=-1)
        merged = g.merge_pc_feeds({"a": 1}, None)
        self.assertEqual(merged, {"a": 1})
        merged["a"] = 2
        self.assertEqual(merged, {"a": 2})

    def test_q8a6_count_aggregation_and_u24_regression_pure(self):
        baseline = {
            "k1": {"q8a6_zero": True, "q8a6_halo": False},
            "k2": {"q8a6_zero": False, "q8a6_halo": True},
            "k3": {"q8a6_zero": False, "q8a6_halo": False},
            "k4": {"q8a6_zero": True, "q8a6_halo": True},
        }
        variant = {
            "k1": {"q8a6_zero": False, "q8a6_halo": False},   # rescued
            "k2": {"q8a6_zero": False, "q8a6_halo": True},    # not rescued
            "k3": {"q8a6_zero": True, "q8a6_halo": False},    # new collapse
            "k4": {"q8a6_zero": False, "q8a6_halo": False},   # rescued
        }
        agg = g.aggregate_q8a6_counts(baseline, variant)
        self.assertEqual(agg["rows"], 4)
        self.assertEqual(agg["baseline_collapses"], 3)
        self.assertEqual(agg["rescued"], 2)
        self.assertEqual(agg["variant_collapses"], 2)
        self.assertEqual(agg["variant_new_collapses"], 1)
        self.assertEqual(agg["baseline_arm_collapses"], {"q8a6_zero": 2, "q8a6_halo": 2})
        self.assertEqual(agg["variant_arm_collapses"], {"q8a6_zero": 1, "q8a6_halo": 1})
        with self.assertRaises(ValueError):
            g.aggregate_q8a6_counts(baseline, {"k1": {"q8a6_zero": False, "q8a6_halo": False}})
        base_u24 = {"ids": [1, 2, 3], "edits": 1}
        self.assertFalse(g.u24_regression(base_u24, {"ids": [1, 2, 3], "edits": 1}))
        self.assertFalse(g.u24_regression(base_u24, {"ids": [1, 2, 3], "edits": 0}))
        self.assertTrue(g.u24_regression(base_u24, {"ids": [1, 2, 4], "edits": 1}))
        self.assertTrue(g.u24_regression(base_u24, {"ids": [1, 2, 3], "edits": 2}))
        self.assertTrue(g.u24_regression(base_u24, {}))


if __name__ == "__main__":
    unittest.main()
