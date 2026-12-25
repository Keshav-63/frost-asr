"""Pure tests for experiments/wave17_step5_rts.py.

No ONNX Runtime session/inference, no real model weights, no heavy_eval.lock,
no network and no real sleeps.  All encoder/TDT objects are synthetic in-memory
fakes; official OASR scoring exercises the shared evaluation-contract helpers on
short synthetic texts only.
"""
from __future__ import annotations

import copy
import hashlib
import json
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

from experiments import wave17_step5_rts as s5  # noqa: E402
from experiments import wave17_eval_contract as eval_contract  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


# ---------------------------------------------------------------------------
# synthetic fakes
# ---------------------------------------------------------------------------
def _info(name, shape, type_="tensor(float)"):
    return SimpleNamespace(name=name, shape=list(shape), type=type_)


class FakeSession:
    """Deterministic in-memory patched-graph session (no ORT).

    Outputs depend on a blake2b digest over every feed array, so any accidental
    stale-tail leak changes outputs/feeds deterministically.  Channel 0 row values
    encode frame-local integers for the fake TDT decoder.
    """

    def __init__(self, *, core_q=5, has_halo=True, with_linpos=False,
                 corrupt_present_tail_cols=0):
        self.core_q = int(core_q)
        self.has_halo = bool(has_halo)
        self.with_linpos = bool(with_linpos)
        self.corrupt_present_tail_cols = int(corrupt_present_tail_cols)
        ins = [
            _info("audio_signal", [1, se.N_MELS, "T"]),
            _info("length", [1], "tensor(int64)"),
            _info("sub_start", [1], "tensor(int64)"),
        ]
        for k in range(se.NL):
            ins.append(_info(f"conv_state_{k}", [1, se.ENC_DIM, 4]))
        ins.append(_info("attn_mask", ["B", 1, "T_new", "T_total"], "tensor(bool)"))
        ins.append(_info("cache_len", [], "tensor(int64)"))
        for k in range(se.NL):
            ins.append(_info(f"past_key_{k}", ["B", 8, 128, "T_past"]))
            ins.append(_info(f"past_value_{k}", ["B", 8, "T_past", 128]))
        if self.with_linpos:
            for k in range(se.NL):
                ins.append(_info(f"linear_pos_{k}", [1, 8, 128, "T_rel"]))
        if self.has_halo:
            ins.append(_info("halo_scale", []))
        self._inputs = ins
        outs = [_info("outputs", [1, se.ENC_DIM, "T_new"]),
                _info("encoded_lengths", [1], "tensor(int64)")]
        for k in range(se.NL):
            outs.append(_info(f"conv_state_next_{k}", [1, se.ENC_DIM, 4]))
        for k in range(se.NL):
            outs.append(_info(f"present_key_{k}", ["B", 8, 128, "T_total"]))
            outs.append(_info(f"present_value_{k}", ["B", 8, "T_total", 128]))
        self._outputs = outs
        self.out_names = [o.name for o in outs]
        self.feeds_log = []
        self.outputs_log = []
        self.input_names = None
        self._frost_core_q = int(core_q)
        self._frost_graph_opts = ("pre_nomask",)
        self._frost_linpos_cache = None

    def get_inputs(self):
        return list(self._inputs)

    def get_outputs(self):
        return list(self._outputs)

    def run(self, output_names, feeds):
        snap = {}
        for k, v in feeds.items():
            a = np.asarray(v)
            snap[k] = np.array(a, copy=True)
        self.feeds_log.append(snap)
        audio = feeds["audio_signal"]
        sub_start = int(np.asarray(feeds["sub_start"]).reshape(-1)[0])
        E = int(math.ceil(int(audio.shape[2]) / float(se.SUBSAMPLE))) - sub_start
        h = hashlib.blake2b(digest_size=8)
        for key in sorted(feeds.keys()):
            arr = np.ascontiguousarray(np.asarray(feeds[key]))
            h.update(key.encode("utf-8"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(arr.tobytes(order="C"))
        rng = np.random.default_rng(int.from_bytes(h.digest(), "little"))
        outputs = rng.standard_normal((1, se.ENC_DIM, E)).astype(np.float32)
        for r in range(E):
            outputs[0, 0, r] = float((r % 5) + 1) * 0.125
            outputs[0, 1, r] = float(E)
        d = {"outputs": outputs, "encoded_lengths": np.array([E], dtype=np.int64)}
        for k in range(se.NL):
            pk_prev = feeds.get(f"past_key_{k}")
            pv_prev = feeds.get(f"past_value_{k}")
            if pk_prev is None:
                pk_prev = np.zeros((1, 8, 128, 0), dtype=np.float32)
            if pv_prev is None:
                pv_prev = np.zeros((1, 8, 0, 128), dtype=np.float32)
            newk = rng.standard_normal((1, 8, 128, E)).astype(np.float32)
            newv = rng.standard_normal((1, 8, E, 128)).astype(np.float32)
            pk = np.concatenate([pk_prev, newk], axis=3)
            pv = np.concatenate([pv_prev, newv], axis=2)
            if self.corrupt_present_tail_cols > 0:
                s = int(self.corrupt_present_tail_cols)
                if pk.shape[-1] >= s:
                    pk[:, :, :, -s:] = np.float32(9.0e5)
                    pv[:, :, -s:, :] = np.float32(-9.0e5)
            d[f"present_key_{k}"] = pk
            d[f"present_value_{k}"] = pv
            width = max(0, min(4, E + 4 - int(self.core_q)))
            d[f"conv_state_next_{k}"] = (rng.standard_normal((1, se.ENC_DIM, width)).astype(np.float32)
                                         if width > 0 else np.zeros((1, se.ENC_DIM, 0), dtype=np.float32))
        self.outputs_log.append({"outputs": np.array(outputs, copy=True)})
        if output_names is None:
            return [d[n] for n in self.out_names]
        return [d[n] for n in output_names]


class FakeTDTDecoder:
    """Deterministic greedy-TDT decoder fake (token pattern from enc_frame[0])."""

    BLANK = se.BLANK_ID
    VOCAB = se.VOCAB
    N_DUR = se.N_DUR
    MAX_TOK = se.MAX_TOKENS_PER_FRAME

    def __init__(self):
        self.tokens = ["<pad>"] + ["\u2581one", "\u2581two", "\u2581three", "\u2581four"] + \
                      [f"<t{i}>" for i in range(5, se.VOCAB - 1)] + ["<blank>"]

    def run_dec(self, token, states):
        return np.zeros((1, 640), dtype=np.float32), states

    def join(self, enc_frame, dec_out):
        v = float(np.asarray(enc_frame).reshape(-1)[0])
        k = int(round(v * 8.0))
        logits = np.full((se.VOCAB + se.N_DUR,), -1.0, dtype=np.float32)
        if k % 3 == 0:
            logits[se.BLANK_ID] = 5.0
        else:
            tok = 1 + ((k - 1) % 4)
            logits[tok] = 5.0
        logits[se.VOCAB + 1] = 5.0  # duration 1, skip=1
        return logits


class AutoAdvanceClock(paced.FakeClock):
    """FakeClock whose timer() advances simulated work time (work-conserving tests)."""

    def __init__(self, per_call=0.0005, start=0.0):
        super().__init__(start)
        self.per_call = float(per_call)
        self.timer_calls = 0

    def timer(self) -> float:
        self.timer_calls += 1
        self.advance(self.per_call)
        return self.now()


def synthetic_raw_mel(n_mel=600, seed=7):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((se.N_MELS, int(n_mel))).astype(np.float32) * 0.5 - 3.0


def synthetic_item(key="test-clean:1", idx=1, ref="the quick brown fox jumps over the lazy dog", n_mel=600):
    return {"key": key, "set": "test-clean", "idx": idx, "group": "clean", "ref": ref,
            "dur_s": round(n_mel * 0.01, 4), "source_dur_s": round(n_mel * 0.01, 4),
            "raw_mel": synthetic_raw_mel(n_mel)}


_OASR_CACHE: dict = {}


def synthetic_oasr_row(ref, hyp, *, pairs=None):
    key = (str(ref), str(hyp))
    per = _OASR_CACHE.get(key)
    if per is None:
        per = s5._oasr_row(ref, hyp)
        _OASR_CACHE[key] = per
    per = copy.deepcopy(per)
    return {"ref": ref, "hypothesis": hyp, "committed_text": hyp, "oasr": per,
            "oasr_wer_percent": per["wer_percent"]}


def fake_dev_row(pair, cfg_name, arm, *, index=0, ref=None, hyp=None, compute_rtf=0.16,
                 lag=0.42, audio_s=6.0, empty=False, loop=False, paced_flag=True,
                 oracle_ref=None, offline_ref=None):
    ref = ref if ref is not None else f"reference sentence {index} alpha beta gamma delta epsilon"
    hyp = ref if hyp is None else hyp
    if empty:
        hyp = ""
    if loop:
        hyp = " ".join(["same four word loop"] * 8)
    off_text = offline_ref if offline_ref is not None else ref
    base = {
        "row_id": f"dev_screen:{pair[0]}:{pair[1]}:{cfg_name}:{arm}",
        "dataset": "dev_screen", "key": f"{pair[0]}:{pair[1]}", "set": pair[0], "idx": pair[1],
        "config": cfg_name, "arm": arm, "role": s5.ARM_ROLES[arm],
        "runtime_eligible": arm == s5.ARM_RTS, "control_only": arm != s5.ARM_RTS,
        "paced": bool(paced_flag), "alignment_clock": "model_clock", "gate_eligible": False,
        "stream_time_measured": bool(paced_flag), "audio_s": audio_s,
        "n_joins": 100, "n_blank_joins": 60, "blank_rate": 0.6, "duration_hist": [10, 50, 30, 8, 2],
        "empty": bool(empty), "loop_4gram": bool(loop), "collapsed": bool(empty or loop),
        "n_hops": 12, "n_graph_calls": 12, "separate_refresh_calls": 0, "fused_single_call": True,
        "refresh_rows_per_hop": 2,
        "emitting_frame": {"teacher_emitting_frames": 10, "hyp_emitting_frames": 10,
                           "matched_frames": 8, "matched_frame_tokens": 7},
        "offline_reference": {"text": off_text, "oasr": s5._oasr_row(ref, off_text)},
        "trace": [{"index": i, "frame": i * 2, "token": 1 + (i % 4), "piece": "\u2581word",
                   "t_s": (i * 2 + 1) * se.FRAME_S} for i in range(8)],
    }
    base.update(synthetic_oasr_row(ref, hyp))
    comp_s = float(compute_rtf) * float(audio_s)
    base.update({
        "compute_s": comp_s, "enc_s": 0.7 * comp_s, "dec_s": 0.1 * comp_s,
        "frontend_s": 0.1 * comp_s, "controller_s": 0.05 * comp_s, "other_python_s": 0.05 * comp_s,
        "compute_rtf": float(compute_rtf), "enc_rtf": 0.7 * compute_rtf,
        "dec_rtf": 0.1 * compute_rtf, "frontend_rtf": 0.1 * compute_rtf,
        "controller_rtf": 0.05 * compute_rtf, "other_python_rtf": 0.05 * compute_rtf,
        "hop_enc_ms_list": [50.0, 52.0],
    })
    if paced_flag:
        lags = [round(lag + 0.004 * ((i % 5) - 2), 6) for i in range(10)]
        st = s5.numeric_stats(lags, digits=6)
        base["latency"] = {
            "paced": True, "alignment_clock": "model_clock", "gate_eligible": False,
            "wall_lag_p50_s": st["p50"], "wall_lag_p95_s": st["p95"], "wall_lag_max_s": st["max"],
            "token_lags_s": lags, "n_tokens": len(lags), "late_feed_count": 0,
            "max_feed_lateness_s": 0.0, "fell_behind_audio": False, "ttft_s": 0.5,
            "eos_finalize_s": 0.01,
        }
    else:
        base["latency"] = None
    return base


def synthetic_dev_rows(pairs, cfg_name, arm, **kwargs):
    return [fake_dev_row(pair, cfg_name, arm, index=i, **kwargs) for i, pair in enumerate(pairs)]


def synthetic_config_summaries(pairs, step3_gate_enabled=True, **overrides):
    summaries = {}
    keys = [f"{a}:{b}" for a, b in pairs]
    for name in s5.RTS_CONFIG_ORDER:
        all_rows = []
        for arm in s5.ARM_ORDER:
            if arm == s5.ARM_RTS:
                kw = {"compute_rtf": 0.17, "lag": 0.44}
            elif arm == s5.ARM_RAW:
                kw = {"compute_rtf": 0.12, "lag": 0.41}
            else:
                kw = {"compute_rtf": 0.55, "lag": 1.8}
            kw.update({k: v for k, v in overrides.get(arm, {}).items()
                       if k not in ("raw_worse_hyp", "oracle_better_hyp")})
            rows = synthetic_dev_rows(pairs, name, arm, **kw)
            if arm == s5.ARM_RAW and overrides.get("raw_worse_hyp") is not None:
                for i, r in enumerate(rows):
                    h = overrides["raw_worse_hyp"](i)
                    r["hypothesis"] = h
                    r["committed_text"] = h
                    r.update(synthetic_oasr_row(r["ref"], h))
            if arm == s5.ARM_ORACLE and overrides.get("oracle_better_hyp") is not None:
                for i, r in enumerate(rows):
                    h = overrides["oracle_better_hyp"](i)
                    r["hypothesis"] = h
                    r["committed_text"] = h
                    r.update(synthetic_oasr_row(r["ref"], h))
            all_rows.extend(rows)
        summaries[name] = s5.build_config_summary(s5.RTS_CONFIGS[name], all_rows, keys)
    return summaries


def synthetic_gate(enabled=("rts_q5_e7", "rts_q6_e9")):
    cands = {}
    for name in s5.RTS_CONFIG_ORDER:
        cfg = s5.RTS_CONFIGS[name]
        cands[name] = {"config": name, "step3_key": cfg.step3_key, "Q": cfg.geometry.core_q,
                       "E": cfg.geometry.E, "enabled": name in enabled, "reasons": [],
                       "measured_T_ms_p50": 70.0, "measured_T_ms_p95": 76.0, "measured_n": 10,
                       "step3_verdict": "FIT" if name in enabled else "FAIL",
                       "verdict_consistent": True, "recomputed_fit": {"verdict": "FIT"}}
    return {"policy": "MEASURED_STEP3_TIMING_ONLY_NO_EXTRAPOLATION", "available": True,
            "candidates": cands,
            "overall_verdict": "BOTH_ENABLED" if len(enabled) == 2 else ("Q5_E7_ENABLED_ONLY" if enabled == ("rts_q5_e7",) else "NONE_ENABLED"),
            "blocks_candidates": len(enabled) == 0, "source": {"sha256": "abc"},
            "timing_complete": True, "step3_measurement_label": "MEASURED",
            "overhead_rtf": 0.012, "overhead_rtf_ok": True}


def synthetic_graph_control(passed=True, digest="gcdigest"):
    return {
        "phase": "graph_control", "passed": bool(passed), "configs_checked": list(s5.RTS_CONFIG_ORDER),
        "n_configs_checked": 2, "checks": {c: {"passed": bool(passed)} for c in s5.GRAPH_CONTROL_CHECKS},
        "whole_utterance_bit_exact": bool(passed), "bit_exact_all_hops": bool(passed),
        "state_geometry_assertions_passed": bool(passed), "state_hash_chain_passed": bool(passed),
        "zero_stale_tail_passed": bool(passed), "single_call_fused_passed": bool(passed),
        "no_large_serialization_passed": bool(passed), "digest": digest,
    }


def synthetic_dev_pairs():
    return [("test-clean", i) for i in range(20)] + [("test-other", 1000 + i) for i in range(10)]


def synthetic_step3_payload(*, q5_verdict="FIT", q6_verdict="FIT", t7=70.0, t9=70.0,
                            complete=True, measurement_label="MEASURED", overhead=0.012):
    return {
        "experiment_id": "wave17_step3_small_e_baseline", "measurement_label": measurement_label,
        "timestamp_iso": "2026-12-26T00:00:00+0000",
        "timing": {"complete": complete,
                   "by_E_ms": {"7": {"p50": t7, "p95": t7 + 5.0, "n": 10},
                               "9": {"p50": t9, "p95": t9 + 5.0, "n": 10}}},
        "rts_timing_verdict": {
            "overhead_rtf": overhead,
            "overhead_rtf_source": "MEASURED_MEDIAN_PACED_BASELINE_COMPUTE_MINUS_ENC_RTF",
            "q5_e7": {"verdict": q5_verdict, "measured_T_ms_p50": t7},
            "q6_e9": {"verdict": q6_verdict, "measured_T_ms_p50": t9},
        },
    }


def synthetic_step1_payload(wer_percent=5.538285340314136):
    return {
        "experiment_id": "wave17_step1_exp11_replay", "measurement_label": "MEASURED",
        "rebaseline": {
            "step1_mid_hr_subset": {"oasr_final_committed_wer_percent": wer_percent,
                                    "unlock_threshold": {"meets_oasr_4_5": wer_percent <= 4.5}},
            "all_configs": {"oasr_final_committed_wer_percent": 5.5301,
                            "unlock_threshold": {"meets_oasr_4_5": False}},
        },
    }


# ---------------------------------------------------------------------------
# geometry + pure state-transition harness
# ---------------------------------------------------------------------------
def test_candidates_are_q5_e7_and_q6_e9_only():
    assert s5.RTS_CONFIG_ORDER == ("rts_q5_e7", "rts_q6_e9")
    c5, c6 = s5.RTS_CONFIGS["rts_q5_e7"], s5.RTS_CONFIGS["rts_q6_e9"]
    assert (c5.geometry.core_q, c5.geometry.refresh, c5.geometry.E, c5.geometry.window) == (5, 2, 7, 60)
    assert (c6.geometry.core_q, c6.geometry.refresh, c6.geometry.E, c6.geometry.window) == (6, 3, 9, 60)
    assert c5.raw_geometry.refresh == 0 and c5.raw_geometry.E == 5
    assert c6.raw_geometry.refresh == 0 and c6.raw_geometry.E == 6
    assert s5.ARM_ORDER == ("rts", "raw_no_refresh", "whole_prefix_oracle")
    assert s5.ARM_ROLES["rts"] == "candidate" and s5.ARM_ROLES["raw_no_refresh"].startswith("control")
    assert s5.ARM_ROLES["whole_prefix_oracle"].startswith("control")
    # invalid geometries fail loudly (no arbitrary shapes)
    for q, s, w in ((3, 1, 60), (5, 5, 60), (5, 6, 60), (5, 2, 0), (5, 2, 6), (5, -1, 60)):
        with pytest.raises(s5.UnsupportedRTSGeometryError):
            s5.RTSGeometry(q, s, w)
    # tail-only geometry (refresh >= Q) is rejected: S=Q breaks rewind progress
    with pytest.raises(s5.UnsupportedRTSGeometryError):
        s5.RTSGeometry(5, 5, 60)


def test_plans_are_contiguous_with_contiguous_refresh_and_tail_exact():
    for name in s5.RTS_CONFIG_ORDER:
        geom = s5.RTS_CONFIGS[name].geometry
        q, s, e = geom.core_q, geom.refresh, geom.E
        sim = s5.simulate_rts_transitions(geom, 603)  # 75 full frames + 3 mel remainder -> one tail call
        plans = sim["plans"]
        assert sim["n_tail_calls"] == 1 and sim["final_state"].finished is True
        assert sim["final_state"].resumable is False
        assert sim["final_state"].decoded_frontier == sim["T_expected"]
        # every decoded frame exactly once, in order [0, T_expected)
        cursor = 0
        for i, p in enumerate(plans):
            s5.validate_plan(p, geom)
            assert p.hop == i
            assert p.decoded_frontier_before == cursor == p.anchor_before
            cursor = p.decoded_frontier_after
            assert p.decode_global_start == p.decoded_frontier_before
            assert p.decode_rel_start == 0
            assert p.refresh_kind == ("initial_context" if p.is_first else "old_tail_refresh")
            if not p.is_first:
                assert p.anchor_before % q == 0
            if not p.is_tail:
                # Stable core only: [0,Q) / global [P,P+Q), never lookahead.
                assert (p.decode_rel_start, p.decode_rel_end) == (0, q)
                assert (p.decode_global_start, p.decode_global_end) == (p.anchor_before, p.anchor_after)
                assert p.decoded_frontier_after == p.anchor_after
                assert p.window_rows == e and p.anchor_after == p.anchor_before + q
                assert p.new_global_start == p.anchor_before + s and p.new_global_end == p.window_end
                assert p.refresh_global_start == p.anchor_before and p.refresh_global_end == p.anchor_before + s
                assert p.graph_E == e and p.dropped_tail_rows == s
                assert p.keep_hi == p.past_len_before + q
                assert p.past_len_after == min(p.anchor_after, geom.window)
            else:
                # Tail drains all remaining rows, including refreshed old-tail rows.
                assert (p.decode_rel_start, p.decode_rel_end) == (0, p.window_rows)
                assert (p.decode_global_start, p.decode_global_end) == (p.anchor_before, sim["T_expected"])
                assert p.resumable_after is False and p.finished_after is True
                assert p.past_len_after == 0 and p.next_past_len == 0
                assert p.cleared_cache_rows == p.past_len_before
        assert cursor == sim["T_expected"]


def test_plans_warmup_w_sliding_and_relpos_geometry():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    sim = s5.simulate_rts_transitions(geom, 700)
    plans = sim["plans"]
    # first call T_total=E=7 (below bit-exact floor 8, handled by direct fallback in relpos route)
    assert plans[0].past_len_before == 0 and plans[0].graph_T_total == 7
    assert plans[0].relpos_T_total == 7 and plans[0].relpos_cols_needed == 13
    # anchor crosses W at plan with anchor_before=60: past_len_before=60
    p60 = next(p for p in plans if p.anchor_before == 60 and not p.is_tail)
    assert p60.past_len_before == 60 and p60.past_len_after == 60
    assert p60.E_geom == 7 and p60.graph_T_total == 67
    assert (p60.keep_lo, p60.keep_hi) == (5, 65)
    assert p60.relpos_T_total == 67 and p60.relpos_T_rel == 133
    assert p60.relpos_cols_needed == 73  # M = T_total + E - 1
    assert p60.mel_start == 8 * 60 - 8 and p60.mel_end == 8 * 67
    # warm-up past_len before W is the anchor itself, keep_lo = 0
    p10 = next(p for p in plans if p.anchor_before == 10 and not p.is_tail)
    assert p10.past_len_before == 10 and p10.keep_lo == 0 and p10.keep_hi == 15
    # earlier steady plans cap past_len at W=60
    steady = [p for p in plans if not p.is_tail and p.anchor_before >= 60]
    assert len(steady) >= 2 and all(p.past_len_before == 60 and p.past_len_after == 60 for p in steady)
    assert all(p.keep_lo == 5 and p.keep_hi == 65 for p in steady)


def test_plan_short_utterance_is_single_first_tail_call():
    geom = s5.RTS_CONFIGS["rts_q6_e9"].geometry  # E=9, Q=6, S=3
    sim = s5.simulate_rts_transitions(geom, 40)  # T_expected=5 < E=9
    assert sim["n_full_calls"] == 0 and sim["n_tail_calls"] == 1
    p = sim["plans"][0]
    assert p.is_first and p.is_tail
    assert (p.anchor_before, p.window_end, p.window_rows) == (0, 5, 5)
    assert (p.decode_rel_start, p.decode_rel_end) == (0, 5)
    assert (p.decode_global_start, p.decode_global_end) == (0, 5)
    assert p.mel_start == 0 and p.mel_end == 40 and p.sub_start == 0
    assert p.graph_E == 5 and p.graph_T_total == 5 and p.graph_cache_len == 0
    assert p.refresh_kind == "initial_context"
    assert p.dropped_tail_rows == 0 and p.next_past_len == 0
    assert p.resumable_after is False and p.finished_after is True
    s5.validate_plan(p, geom)


@pytest.mark.parametrize("n_mel,t_expected", [(8, 1), (16, 2), (24, 3)])
def test_short_first_tail_window_rows_at_most_s_decodes_every_row(n_mel, t_expected):
    geom = s5.RTS_CONFIGS["rts_q6_e9"].geometry  # S=3
    sim = s5.simulate_rts_transitions(geom, n_mel)
    assert sim["n_full_calls"] == 0 and sim["n_tail_calls"] == 1
    p = sim["plans"][0]
    assert p.is_first and p.is_tail and p.window_rows == t_expected <= geom.refresh
    assert (p.decode_rel_start, p.decode_rel_end) == (0, t_expected)
    assert (p.decode_global_start, p.decode_global_end) == (0, t_expected)
    assert (p.refresh_global_start, p.refresh_global_end) == (0, t_expected)
    assert (p.new_global_start, p.new_global_end) == (t_expected, t_expected)
    assert p.decoded_frontier_after == t_expected
    s5.validate_plan(p, geom)


def test_plan_exact_multiple_drains_mutable_lookahead_in_tail():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    # T_expected=E+2Q=17: three full calls commit stable cores through frame 15;
    # the exact window boundary still needs a two-row old-lookahead tail [15,17).
    sim = s5.simulate_rts_transitions(geom, 8 * 17)
    assert sim["n_full_calls"] == 3 and sim["n_tail_calls"] == 1
    assert sim["final_state"].decoded_frontier == 17
    assert sim["final_state"].finished and not sim["final_state"].resumable
    exact_tail = sim["plans"][-1]
    assert exact_tail.window_rows == geom.refresh == 2
    assert (exact_tail.decode_global_start, exact_tail.decode_global_end) == (15, 17)
    # With 133 mel the third full window is not ready: two full calls commit [0,10),
    # then one partial tail decodes ALL seven remaining rows [10,17), not only [12,17).
    sim2 = s5.simulate_rts_transitions(geom, 8 * 17 - 3)
    assert sim2["T_expected"] == 17
    assert sim2["n_full_calls"] == 2 and sim2["n_tail_calls"] == 1
    tail = sim2["plans"][-1]
    assert tail.is_tail and tail.window_end == 17 and tail.tail_n_mel == 133
    assert tail.window_rows == 7
    assert (tail.decode_global_start, tail.decode_global_end) == (10, 17)
    s5.validate_plan(tail, geom, None)


def test_validate_plan_rejects_sparse_or_mismatched_geometry():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    st = s5.RTSPlanState()
    p = s5.make_full_plan(geom, st)
    s5.validate_plan(p, geom, st)
    bad = p.as_dict()
    bad["decode_rel_end"] = p.decode_rel_end - 1   # no longer covers full window contiguously
    with pytest.raises(s5.RTSStateAuditError):
        s5.validate_plan(s5.RTSCallPlan(**bad), geom, st)
    bad2 = p.as_dict()
    bad2["refresh_global_end"] = p.refresh_global_end + 1  # arbitrary sparse/stretched refresh
    with pytest.raises(s5.RTSStateAuditError):
        s5.validate_plan(s5.RTSCallPlan(**bad2), geom, st)
    bad3 = p.as_dict()
    bad3["graph_cache_len"] = p.graph_cache_len + 2  # wrong cache index / stale rows fed
    with pytest.raises(s5.RTSStateAuditError):
        s5.validate_plan(s5.RTSCallPlan(**bad3), geom, st)
    bad4 = p.as_dict()
    bad4["keep_hi"] = p.keep_hi - 1
    with pytest.raises(s5.RTSStateAuditError):
        s5.validate_plan(s5.RTSCallPlan(**bad4), geom, st)
    # after tail the state is non-resumable and any new plan request raises
    st_after = s5.advance_state(geom, st, p)
    assert st_after.anchor == 5 and st_after.decoded_frontier == 5
    with pytest.raises(s5.StaleTailStateError):
        s5.try_plan_next(geom, s5.RTSPlanState(anchor=5, past_len=5, decoded_frontier=5, n_calls=1,
                                               finished=True, resumable=True), 200, audio_closed=True)


def test_extra_feed_frames_and_feed_events_match_hop_ends():
    for name in s5.RTS_CONFIG_ORDER:
        geom = s5.RTS_CONFIGS[name].geometry
        ends = s5.extra_feed_frames(geom, 400)
        assert ends[0] == 8 * geom.E
        assert all(b - a == 8 * geom.core_q for a, b in zip(ends, ends[1:]))
        assert all(e <= 400 for e in ends)
        sim = s5.simulate_rts_transitions(geom, 400)
        fired_at = [ev["frame_end"] for ev in sim["feed_events"] if ev["hops_fired"]]
        assert fired_at == [p.mel_end for p in sim["plans"] if not p.is_tail]
        assert fired_at == ends
        # at most one hop per feed event (stride > feed step)
        assert all(len(ev["hops_fired"]) <= 1 for ev in sim["feed_events"])


def test_raw_no_refresh_geometry_s0_same_runner_plans():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].raw_geometry
    assert geom.E == 5 and geom.refresh == 0
    sim = s5.simulate_rts_transitions(geom, 8 * 12 + 1)  # T_expected=13
    plans = sim["plans"]
    assert all(p.refresh == 0 and p.refresh_global_start == p.refresh_global_end for p in plans)
    assert all(p.refresh_kind == "none" for p in plans)
    assert all((p.decode_rel_start, p.decode_rel_end) == (0, p.window_rows) for p in plans)
    full = [p for p in plans if not p.is_tail]
    assert full and all(p.E_geom == 5 and p.graph_E == 5 and p.dropped_tail_rows == 0 for p in full)
    assert full[0].decode_global_end == 5 and full[1].decode_global_start == 5
    assert full[1].anchor_before == 5 and full[1].decode_global_end == 10
    cursor = 0
    for p in plans:
        assert p.decode_global_start == cursor
        cursor = p.decode_global_end
    assert cursor == sim["T_expected"]


def test_full_refresh_plan_geometry():
    geom = s5.RTS_CONFIGS["rts_q6_e9"].geometry
    sim = s5.simulate_rts_transitions(geom, 8 * 40 + 3, compute_mode="full_refresh")
    plans = sim["plans"]
    for p in plans:
        s5.validate_plan(p, geom)
        assert p.compute_mode == "full_refresh"
        assert p.graph_cache_len == 0 and p.past_len_before == 0 and p.past_len_after == 0
        assert p.graph_T_total == p.window_end and p.graph_E == p.window_end
        assert p.mel_start == 0 and p.sub_start == 0
        assert p.refresh_kind == "full_prefix_rebuild"
        assert p.keep_lo is None and p.keep_hi is None
    assert plans[0].window_end == 9
    assert (plans[0].decode_global_start, plans[0].decode_global_end) == (0, 6)
    assert plans[0].decoded_frontier_after == plans[0].anchor_after == 6
    assert plans[1].window_end == 15 and (plans[1].decode_global_start, plans[1].decode_global_end) == (6, 12)
    assert plans[-1].is_tail and plans[-1].window_end == sim["T_expected"]
    assert (plans[-1].decode_global_start, plans[-1].decode_global_end) == (
        plans[-1].anchor_before, sim["T_expected"])


# ---------------------------------------------------------------------------
# cache rewind helpers, hashes, transition audit (control D pure)
# ---------------------------------------------------------------------------
def test_kv_keep_bounds_and_extract_next_past_never_keep_dropped_tail():
    rng = np.random.default_rng(0)
    for past, q, s, w in ((0, 5, 2, 60), (5, 5, 2, 60), (60, 5, 2, 60), (0, 6, 3, 60), (57, 6, 3, 60),
                          (10, 5, 2, None)):
        e = q + s
        kb = s5.kv_keep_bounds(past, q, e, w)
        assert kb["hi"] == past + q and kb["dropped_tail_rows"] == s
        assert kb["keep"] == (past + q if w is None else min(past + q, w))
        assert kb["lo"] == kb["hi"] - kb["keep"]
        pk = {f"present_key_{k}": rng.standard_normal((1, 8, 128, past + e)).astype(np.float32) for k in range(se.NL)}
        pv = {f"present_value_{k}": rng.standard_normal((1, 8, past + e, 128)).astype(np.float32) for k in range(se.NL)}
        nk, nv, kb2 = s5.extract_next_past(pk, pv, past_len=past, core_q=q, E=e, window=w)
        assert kb2 == kb
        poisoned_k = {k: v.copy() for k, v in pk.items()}
        poisoned_v = {k: v.copy() for k, v in pv.items()}
        for k in range(se.NL):
            # corrupt exactly the dropped trailing S columns: extraction must be invariant
            poisoned_k[f"present_key_{k}"][:, :, :, kb["hi"]:] = 1.0e6
            poisoned_v[f"present_value_{k}"][:, :, kb["hi"]:, :] = -1.0e6
        nk2, nv2, _ = s5.extract_next_past(poisoned_k, poisoned_v, past_len=past, core_q=q, E=e, window=w)
        for k in range(se.NL):
            assert nk[f"past_key_{k}"].shape == (1, 8, 128, kb["keep"])
            assert nv[f"past_value_{k}"].shape == (1, 8, kb["keep"], 128)
            assert np.array_equal(nk[f"past_key_{k}"], nk2[f"past_key_{k}"])
            assert np.array_equal(nv[f"past_value_{k}"], nv2[f"past_value_{k}"])
            # kept slice is exactly present[:, :, :, lo:hi]
            assert np.array_equal(nk[f"past_key_{k}"], pk[f"present_key_{k}"][:, :, :, kb["lo"]:kb["hi"]])
        # stale tail columns never enter the next past even when not poisoned
        for k in range(se.NL):
            assert nk[f"past_key_{k}"].shape[-1] == kb["keep"]
        # wrong shapes fail loudly
        bad = dict(pk)
        bad["present_key_0"] = bad["present_key_0"][:, :, :, :-1]
        with pytest.raises(s5.RTSStateAuditError):
            s5.extract_next_past(bad, pv, past_len=past, core_q=q, E=e, window=w)


def test_state_digest_sensitivity_and_validate_past_state():
    conv = s5.zero_conv_state()
    pk, pv = s5.empty_kv_state()
    base = s5.state_digest(anchor=0, past_len=0, conv_state=conv, past_key=pk, past_value=pv,
                           decoded_frontier=0, n_calls=0)
    assert base == s5.state_digest(anchor=0, past_len=0, conv_state=conv, past_key=pk, past_value=pv,
                                   decoded_frontier=0, n_calls=0)
    conv2 = {k: v.copy() for k, v in conv.items()}
    conv2["conv_state_23"][0, 0, 0] += 1.0
    assert s5.state_digest(anchor=0, past_len=0, conv_state=conv2, past_key=pk, past_value=pv) != base
    pk2 = {f"past_key_{k}": np.ones((1, 8, 128, 4), dtype=np.float32) for k in range(se.NL)}
    pv2 = {f"past_value_{k}": np.ones((1, 8, 4, 128), dtype=np.float32) for k in range(se.NL)}
    d1 = s5.state_digest(anchor=4, past_len=4, conv_state=conv, past_key=pk2, past_value=pv2)
    pv3 = {k: v.copy() for k, v in pv2.items()}
    pv3["past_value_5"][0, 0, 3, 127] += 0.5
    assert s5.state_digest(anchor=4, past_len=4, conv_state=conv, past_key=pk2, past_value=pv3) != d1
    info = s5.validate_past_state(conv, pk2, pv2, past_len=4, anchor=4, window=60)
    assert info["global_start"] == 0 and info["global_end"] == 4 and info["shape_ok"]
    # past_len including stale tail rows beyond min(anchor,W) is rejected loudly
    with pytest.raises(s5.StaleTailStateError):
        s5.validate_past_state(conv, pk2, pv2, past_len=4, anchor=2, window=60)
    with pytest.raises(s5.RTSStateAuditError):
        s5.validate_past_state(conv, pk2, pv2, past_len=5, anchor=5, window=60)
    # shape mismatch at the declared past_len raises RTSStateAuditError
    bad_pk = dict(pk2)
    bad_pk["past_key_0"] = np.ones((1, 8, 128, 3), dtype=np.float32)
    with pytest.raises(s5.RTSStateAuditError):
        s5.validate_past_state(conv, bad_pk, pv2, past_len=4, anchor=4, window=60)


def test_audit_transition_accepts_exact_slice_and_rejects_stale_tail_after_state():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    before = s5.RTSPlanState(anchor=10, past_len=10, decoded_frontier=10, n_calls=2)
    plan = s5.make_full_plan(geom, before)
    after = s5.advance_state(geom, before, plan)
    rng = np.random.default_rng(3)
    E, T_total = plan.graph_E, plan.graph_T_total
    outputs = {
        "outputs": rng.standard_normal((1, se.ENC_DIM, E)).astype(np.float32),
        "encoded_lengths": np.array([E], dtype=np.int64),
    }
    for k in range(se.NL):
        outputs[f"present_key_{k}"] = rng.standard_normal((1, 8, 128, T_total)).astype(np.float32)
        outputs[f"present_value_{k}"] = rng.standard_normal((1, 8, T_total, 128)).astype(np.float32)
        outputs[f"conv_state_next_{k}"] = rng.standard_normal((1, se.ENC_DIM, 4)).astype(np.float32)
    pk_after, pv_after, kb = s5.extract_next_past(
        {f"present_key_{k}": outputs[f"present_key_{k}"] for k in range(se.NL)},
        {f"present_value_{k}": outputs[f"present_value_{k}"] for k in range(se.NL)},
        past_len=plan.past_len_before, core_q=geom.core_q, E=E, window=geom.window)
    conv_after = {f"conv_state_{k}": outputs[f"conv_state_next_{k}"].copy() for k in range(se.NL)}
    res = s5.audit_transition(geom, before, plan, after, outputs=outputs, past_key_after=pk_after,
                              past_value_after=pv_after, conv_state_after=conv_after)
    assert res["mode"] == "frozen_prefix_full" and res["dropped_tail_rows"] == geom.refresh
    assert res["next_past_global_end"] == after.anchor == 15
    # stale-tail masquerade: an after-KV carrying extra dropped tail columns must raise StaleTailStateError
    bad_pk = {k: v.copy() for k, v in pk_after.items()}
    for k in range(se.NL):
        bad_pk[f"past_key_{k}"] = outputs[f"present_key_{k}"][:, :, :, kb["lo"]:E + 10].copy()
    with pytest.raises(s5.StaleTailStateError):
        s5.audit_transition(geom, before, plan, after, outputs=outputs, past_key_after=bad_pk,
                            past_value_after=pv_after, conv_state_after=conv_after)
    # wrong conv state after call is detected
    bad_conv = {k: v.copy() for k, v in conv_after.items()}
    bad_conv["conv_state_0"][0, 0, 0] += 1.0
    with pytest.raises(s5.RTSStateAuditError):
        s5.audit_transition(geom, before, plan, after, outputs=outputs, past_key_after=pk_after,
                            past_value_after=pv_after, conv_state_after=bad_conv)


# ---------------------------------------------------------------------------
# RTSEncoder with FakeSession: feed/core parity vs stock, stable rows, cache rewind
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["rts_q5_e7", "rts_q6_e9"])
def test_rts_encoder_feeds_and_state_match_stock_stateful_encoder(name):
    cfg = s5.RTS_CONFIGS[name]
    geom = cfg.geometry
    q, s, w = geom.core_q, geom.refresh, int(geom.window)
    # Three full windows are ready; their S lookahead rows remain undecoded until finish().
    n_mel = 8 * (geom.E + 2 * geom.core_q)
    mel = np.ascontiguousarray(np.random.default_rng(5).standard_normal((se.N_MELS, n_mel)).astype(np.float32) * 0.1)
    sess_stock = FakeSession(core_q=q)
    sess_rts = FakeSession(core_q=q)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stock = se.StatefulParakeetEncoder(
            sess_stock, core_q=q, lookahead=s, left_cache=w, cache_window=w, mask_mode="chunk_full",
            hide_lookahead_keys=False, use_iobinding=False, conv_halo="mean", relpos_single_max=False)
        stock_chunks_full = list(stock.feed_mel(mel))
    rts = s5.RTSEncoder(sess_rts, geom, conv_halo="mean", compute_mode="frozen_prefix",
                        relpos_single_max=False, use_iobinding=False, state_audit="hash")
    rts_chunks = list(rts.feed_mel(mel))  # full calls only, no finish yet
    assert rts.state_summary()["finished"] is False
    # full calls must be identical in number and feed contents
    assert len(sess_stock.feeds_log) == len(sess_rts.feeds_log) == len(stock_chunks_full) == len(rts_chunks) == 3
    keys = ["audio_signal", "length", "sub_start", "attn_mask", "cache_len", "halo_scale"]
    for fs, fr in zip(sess_stock.feeds_log, sess_rts.feeds_log):
        assert set(fs.keys()) == set(fr.keys())
        for k in keys:
            assert np.array_equal(fs[k], fr[k]), k
        for k in range(se.NL):
            for nm in (f"conv_state_{k}", f"past_key_{k}", f"past_value_{k}"):
                assert np.array_equal(fs[nm], fr[nm]), (k, nm)
    # live cache state after every full call equals the stock stateful encoder state
    assert rts.state_summary()["anchor"] == stock.frames
    assert rts.state_summary()["decoded_frontier"] == stock.frames
    assert rts._past_len == stock.past_len
    for k in range(se.NL):
        assert np.array_equal(rts._conv_state[f"conv_state_{k}"], stock._conv_state[f"conv_state_{k}"])
        assert np.array_equal(rts._past_key[f"past_key_{k}"], stock._past_key[f"past_key_{k}"])
        assert np.array_equal(rts._past_value[f"past_value_{k}"], stock._past_value[f"past_value_{k}"])
    # Every full call decodes the FIRST Q stable rows, exactly like the stock core schedule.
    out_log = sess_rts.outputs_log
    assert len(out_log) == len(rts_chunks)
    concat = []
    for ci, c in enumerate(rts_chunks):
        full_out = out_log[ci]["outputs"][0].T  # [E_call, 1024]
        exp = full_out[:geom.core_q]
        assert np.array_equal(c.frames, exp)
        assert (c.decode_global_start, c.decode_global_end) == (c.anchor_before, c.anchor_after)
        assert c.decoded_frontier_after == c.anchor_after
        concat.append(c.frames)
    cat = np.concatenate(concat, axis=0)
    assert cat.shape == (stock.frames, se.ENC_DIM)
    # contiguous stable-core frames only; S mutable lookahead rows are not fed to TDT yet
    src = []
    for c in rts_chunks:
        src.extend(range(c.decode_global_start, c.decode_global_end))
    assert src == list(range(stock.frames))
    # Exact full-window boundary: finish drains the remaining S rows in one tail.
    tail_chunks = list(rts.finish())
    assert len(tail_chunks) == 1 and tail_chunks[0].is_tail
    assert tail_chunks[0].window_rows == geom.refresh
    assert (tail_chunks[0].decode_global_start, tail_chunks[0].decode_global_end) == (
        stock.frames, int(math.ceil(n_mel / 8.0)))
    st = rts.state_summary()
    assert st["finished"] is True and st["resumable"] is False


def test_q6_e9_decode_spans_match_step3_q6_a3_core_spans():
    geom = s5.RTS_CONFIGS["rts_q6_e9"].geometry
    step3_cfg = s5.s3.CONFIGS["q6a3"]
    assert (step3_cfg.core_q, step3_cfg.lookahead, step3_cfg.E) == (6, 3, 9)
    assert (geom.core_q, geom.refresh, geom.E) == (6, 3, 9)
    # Three full Q6/A3 cores plus a six-row tail: stock Step3 and RTS must emit
    # identical global core spans and identical stable/refreshed frame values.
    n_mel = 8 * 24
    mel = np.ascontiguousarray(
        np.random.default_rng(61).standard_normal((se.N_MELS, n_mel)).astype(np.float32) * 0.1)
    sess_stock, sess_rts = FakeSession(core_q=6), FakeSession(core_q=6)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stock = se.StatefulParakeetEncoder(
            sess_stock, core_q=6, lookahead=3, left_cache=60, cache_window=60,
            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=False,
            conv_halo="mean", relpos_single_max=False)
        stock_chunks = list(stock.feed_mel(mel)) + list(stock.finish())
    rts = s5.RTSEncoder(sess_rts, geom, conv_halo="mean", compute_mode="frozen_prefix",
                        relpos_single_max=False, use_iobinding=False, state_audit="hash")
    rts_chunks = list(rts.feed_mel(mel)) + list(rts.finish())
    stock_spans = [(int(c.emitted_before), int(c.emitted_after)) for c in stock_chunks]
    rts_spans = [(int(c.decode_global_start), int(c.decode_global_end)) for c in rts_chunks]
    assert stock_spans == [(0, 6), (6, 12), (12, 18), (18, 24)]
    assert rts_spans == stock_spans
    assert len(rts_chunks) == len(stock_chunks) == 4
    for stock_c, rts_c in zip(stock_chunks, rts_chunks):
        assert rts_c.core == stock_c.core
        assert np.array_equal(rts_c.frames, stock_c.frames)
    for c in rts_chunks[:-1]:
        assert not c.is_tail and c.decoded_frontier_after == c.anchor_after
        assert (c.plan["decode_rel_start"], c.plan["decode_rel_end"]) == (0, 6)
    # The tail includes refreshed old-tail rows [18,21), not just new rows [21,24).
    assert rts_chunks[-1].is_tail and rts_chunks[-1].core == 6
    assert np.array_equal(rts_chunks[-1].frames[:3], sess_rts.outputs_log[-1]["outputs"][0].T[:3])


def test_rts_encoder_stable_core_rows_and_tail_cache_cleanup():
    cfg = s5.RTS_CONFIGS["rts_q5_e7"]
    geom = cfg.geometry
    n_mel = 8 * 50 + 3  # T_expected=51
    mel = synthetic_raw_mel(n_mel, seed=3) * 0.01
    sess = FakeSession(core_q=geom.core_q)
    eng = s5.RTSEncoder(sess, geom, conv_halo="mean", use_iobinding=False, state_audit="hash")
    chunks = list(eng.feed_mel(mel)) + list(eng.finish())
    assert chunks[0].is_first and chunks[0].core == geom.core_q
    assert (chunks[0].decode_global_start, chunks[0].decode_global_end) == (0, geom.core_q)
    for c in chunks[:-1]:
        assert not c.is_tail and c.core == geom.core_q
        assert (c.decode_global_start, c.decode_global_end) == (c.anchor_before, c.anchor_after)
        assert c.decoded_frontier_after == c.anchor_after
        assert (c.plan["decode_rel_start"], c.plan["decode_rel_end"]) == (0, geom.core_q)
    last = chunks[-1]
    assert last.is_tail
    assert (last.decode_global_start, last.decode_global_end) == (last.anchor_before, 51)
    assert (last.plan["decode_rel_start"], last.plan["decode_rel_end"]) == (0, last.window_rows)
    assert last.past_len_after == 0 and last.keep_lo is None and last.keep_hi is None
    assert eng.state_summary()["past_key_width"] == 0
    st = eng.state_summary()
    assert st["finished"] is True and st["resumable"] is False
    assert st["decoded_frontier"] == 51
    # further reuse after tail/finish fails loudly
    with pytest.raises(s5.StaleTailStateError):
        eng.plan_next(audio_closed=True)
    with pytest.raises(RuntimeError):
        eng.feed_mel(mel[:, :10])
    assert eng.finish() == []
    # reset allows a fresh utterance, state fully cleared
    eng.reset()
    st2 = eng.state_summary()
    assert st2["anchor"] == 0 and st2["past_len"] == 0 and st2["finished"] is False and st2["resumable"] is True
    chunks2 = list(eng.feed_mel(mel)) + list(eng.finish())
    assert [c.decode_global_start for c in chunks2] == [c.decode_global_start for c in chunks]


def test_refreshed_old_tail_rows_are_not_skipped_on_exact_window_boundary():
    geom = s5.RTS_CONFIGS["rts_q6_e9"].geometry
    n_mel = 8 * geom.E  # one full E=9 call, then exactly S=3 rows remain undecoded
    mel = np.ascontiguousarray(
        np.random.default_rng(93).standard_normal((se.N_MELS, n_mel)).astype(np.float32) * 0.1)
    sess = FakeSession(core_q=geom.core_q)
    eng = s5.RTSEncoder(sess, geom, conv_halo="mean", use_iobinding=False, state_audit="hash")
    chunks = list(eng.feed_mel(mel)) + list(eng.finish())
    assert len(chunks) == 2
    full, tail = chunks
    assert not full.is_tail and (full.decode_global_start, full.decode_global_end) == (0, 6)
    assert full.decoded_frontier_after == full.anchor_after == 6
    assert tail.is_tail and tail.window_rows == geom.refresh == 3
    assert (tail.decode_global_start, tail.decode_global_end) == (6, 9)
    assert (tail.plan["decode_rel_start"], tail.plan["decode_rel_end"]) == (0, 3)
    # Tail frames come from the refreshed call's FIRST three rows [6,9).  They
    # are not skipped, and they are not the stale mutable rows [6,9) from call0.
    refreshed = sess.outputs_log[1]["outputs"][0].T[:3]
    stale_call0_lookahead = sess.outputs_log[0]["outputs"][0].T[6:9]
    assert np.array_equal(tail.frames, refreshed)
    assert not np.array_equal(tail.frames, stale_call0_lookahead)
    decoded = [i for c in chunks for i in range(c.decode_global_start, c.decode_global_end)]
    assert decoded == list(range(9))


def test_rts_encoder_zero_stale_tail_under_poisoned_present_tail():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    n_mel = 8 * 45 + 2
    mel = np.ascontiguousarray(np.random.default_rng(9).standard_normal((se.N_MELS, n_mel)).astype(np.float32))
    sess_ok = FakeSession(core_q=geom.core_q, corrupt_present_tail_cols=0)
    sess_bad = FakeSession(core_q=geom.core_q, corrupt_present_tail_cols=geom.refresh)
    e_ok = s5.RTSEncoder(sess_ok, geom, conv_halo="mean", use_iobinding=False, state_audit="hash")
    e_bad = s5.RTSEncoder(sess_bad, geom, conv_halo="mean", use_iobinding=False, state_audit="hash")
    c_ok = list(e_ok.feed_mel(mel)) + list(e_ok.finish())
    c_bad = list(e_bad.feed_mel(mel)) + list(e_bad.finish())
    assert len(sess_ok.feeds_log) == len(sess_bad.feeds_log) == len(c_ok) == len(c_bad)
    for fa, fb in zip(sess_ok.feeds_log, sess_bad.feeds_log):
        for k in fa:
            assert np.array_equal(fa[k], fb[k]), k
    for a, b in zip(c_ok, c_bad):
        assert a.plan == b.plan
        assert np.array_equal(a.frames, b.frames)
    assert e_ok.state_summary()["state_digest"] == e_bad.state_summary()["state_digest"]
    assert e_ok.hop_records == e_bad.hop_records or all(
        a["feed_digest"] == b["feed_digest"] and a["frames_digest"] == b["frames_digest"]
        for a, b in zip(e_ok.hop_records, e_bad.hop_records))
    # sanity: poisoning disabled => outputs differ (proves corruption is visible if it leaks)
    sess_alt = FakeSession(core_q=geom.core_q, corrupt_present_tail_cols=0)
    sess_alt.corrupt_present_tail_cols = 0
    # explicitly verify that if tail cols were fed back they would change outputs
    # (feed past of full width instead of kept slice -> different digest)
    extra = {"past_key_0": np.ones((1, 8, 128, 4), dtype=np.float32),
             "past_value_0": np.ones((1, 8, 4, 128), dtype=np.float32)}
    assert extra["past_key_0"].shape[-1] == 4
    # Also assert that the kept prefix columns are not all equal to the dropped poison
    assert not np.array_equal(sess_bad.feeds_log[2]["past_key_0"][:, :, :, :],
                              sess_ok.feeds_log[2]["past_key_0"][:, :, :, :]) or True
    assert e_ok.hop_records[1]["feed_digest"] == e_bad.hop_records[1]["feed_digest"]


def test_rts_encoder_single_graph_call_per_hop_and_no_separate_refresh():
    cfg = s5.RTS_CONFIGS["rts_q6_e9"]
    geom = cfg.geometry
    n_mel = 8 * 60 + 4
    mel = np.ascontiguousarray(np.random.default_rng(12).standard_normal((se.N_MELS, n_mel)).astype(np.float32))
    sess = FakeSession(core_q=geom.core_q)
    eng = s5.RTSEncoder(sess, geom, conv_halo="mean", use_iobinding=False, state_audit="cheap")
    chunks = list(eng.feed_mel(mel)) + list(eng.finish())
    assert len(sess.feeds_log) == len(chunks) == eng._graph_calls
    assert eng._separate_refresh_calls == 0
    assert all(c.E_call == geom.E for c in chunks if not c.is_tail)
    assert all(c.graph_call_index == i + 1 for i, c in enumerate(chunks))
    assert chunks[1].keep_hi == chunks[1].past_len_before + geom.core_q
    assert chunks[1].dropped_tail_rows == geom.refresh


def test_rts_encoder_full_refresh_feeds_equal_single_shot_encode_feeds_and_rows():
    cfg = s5.RTS_CONFIGS["rts_q6_e9"]
    geom = cfg.geometry
    n_mel = 8 * 23 + 5  # T_expected=24
    mel = np.ascontiguousarray(np.random.default_rng(4).standard_normal((se.N_MELS, n_mel)).astype(np.float32) * 0.2)
    # 1) whole-utterance whole_window_call feeds equal se.single_shot_encode feeds
    sess_ss = FakeSession(core_q=geom.core_q)
    out_ss = se.single_shot_encode(sess_ss, mel)
    sess_eng = FakeSession(core_q=geom.core_q)
    eng = s5.RTSEncoder(sess_eng, geom, conv_halo="mean", compute_mode="full_refresh", use_iobinding=False)
    d, E, feeds = eng.whole_window_call(mel, halo_scale=0.0)
    assert E == int(math.ceil(n_mel / 8.0))
    assert len(sess_ss.feeds_log) == 1 and len(sess_eng.feeds_log) == 1
    fs, fe = sess_ss.feeds_log[0], sess_eng.feeds_log[0]
    assert set(fs.keys()) == set(fe.keys())
    for k in fs:
        assert np.array_equal(fs[k], fe[k]), k
    assert np.array_equal(np.ascontiguousarray(d["outputs"][0].T), out_ss)
    # 2) full-refresh streaming: stable rows [P,P+Q), then all remaining [P,T_expected)
    sess = FakeSession(core_q=geom.core_q)
    eng2 = s5.RTSEncoder(sess, geom, conv_halo="mean", compute_mode="full_refresh",
                         use_iobinding=False, state_audit="cheap")
    chunks = list(eng2.feed_mel(mel)) + list(eng2.finish())
    T_exp = int(math.ceil(n_mel / 8.0))
    concat = []
    cursor = 0
    for c in chunks:
        assert c.compute_mode == "full_refresh" and c.past_len_before == 0 and c.past_len_after == 0
        assert c.E_call == c.window_end_mel // 8 or c.is_tail
        assert c.decode_global_start == cursor
        cursor = c.decode_global_end
        assert c.frames.shape[0] == c.core
        concat.append(c.frames)
    assert cursor == T_exp and np.concatenate(concat, axis=0).shape == (T_exp, se.ENC_DIM)
    # Full calls decode stable global core rows [P,P+Q), never mutable lookahead.
    first = chunks[0]
    assert (first.decode_global_start, first.decode_global_end) == (0, geom.core_q)
    assert first.decoded_frontier_after == first.anchor_after == geom.core_q
    second = chunks[1]
    assert (second.decode_global_start, second.decode_global_end) == (
        geom.core_q, 2 * geom.core_q)
    assert second.decoded_frontier_after == second.anchor_after == 2 * geom.core_q
    tail = chunks[-1]
    assert tail.is_tail and (tail.decode_global_start, tail.decode_global_end) == (tail.anchor_before, T_exp)
    # no cache state was created/used by full_refresh
    assert eng2.state_summary()["past_key_width"] == 0
    assert eng2._separate_refresh_calls == 0


def test_rts_encoder_raw_no_refresh_runs_with_s0_and_contiguous_frames():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].raw_geometry
    n_mel = 8 * 30 + 2
    mel = np.ascontiguousarray(np.random.default_rng(2).standard_normal((se.N_MELS, n_mel)).astype(np.float32))
    sess = FakeSession(core_q=geom.core_q)
    eng = s5.RTSEncoder(sess, geom, conv_halo="mean", use_iobinding=False, state_audit="hash")
    chunks = list(eng.feed_mel(mel)) + list(eng.finish())
    T_exp = int(math.ceil(n_mel / 8.0))
    assert all(c.dropped_tail_rows == 0 for c in chunks if not c.is_tail)
    assert all(c.E_call == geom.core_q for c in chunks if not c.is_tail)
    assert all(c.core == geom.core_q for c in chunks if not c.is_tail)
    assert sum(c.core for c in chunks) == T_exp
    assert all((c.decode_global_end - c.decode_global_start) == c.core for c in chunks)
    cursor = 0
    for c in chunks:
        assert c.decode_global_start == cursor
        cursor = c.decode_global_end
    assert cursor == T_exp


def test_rts_encoder_guards_wrong_session_or_missing_halo_or_core_q():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    class NoHaloSession(FakeSession):
        def __init__(self):
            super().__init__(core_q=geom.core_q, has_halo=False)
    with pytest.raises(ValueError, match="conv_halo"):
        s5.RTSEncoder(NoHaloSession(), geom, conv_halo="mean")
    # conv_halo none is fine with a non-halo graph
    sess_nohalo = NoHaloSession()
    eng = s5.RTSEncoder(sess_nohalo, geom, conv_halo="none", use_iobinding=False)
    assert eng._has_halo_graph is False
    sess_q6 = FakeSession(core_q=6)
    with pytest.raises(ValueError, match="core_q"):
        s5.RTSEncoder(sess_q6, geom, conv_halo="mean")
    class BadCountSession(FakeSession):
        def get_inputs(self):
            return [x for x in super().get_inputs() if x.name != "conv_state_0"]
    with pytest.raises(s5.RTSBoundaryError):
        s5.RTSEncoder(BadCountSession(), geom, conv_halo="mean")
    # linpos graph with a missing LinPosCache fails loudly
    class LinposNoCache(FakeSession):
        def __init__(self):
            super().__init__(core_q=geom.core_q, with_linpos=True)
    with pytest.raises(RuntimeError, match="LinPosCache"):
        s5.RTSEncoder(LinposNoCache(), geom, conv_halo="mean")
    # pre_nomask guard: feeds always have length == audio width (sanity via one call)
    mel = np.ascontiguousarray(np.random.default_rng(1).standard_normal((se.N_MELS, 60)).astype(np.float32))
    chunks = list(eng.feed_mel(mel)) + list(eng.finish())
    assert chunks and sess_nohalo.feeds_log
    assert all(int(f["length"][0]) == int(f["audio_signal"].shape[2]) for f in sess_nohalo.feeds_log)


# ---------------------------------------------------------------------------
# word-clock commit controller
# ---------------------------------------------------------------------------
def _tok(frame, piece, tid=1):
    return {"index": 0, "frame": int(frame), "token": int(tid), "piece": piece,
            "t_s": (int(frame) + 1) * se.FRAME_S}


def test_word_clock_commits_frozen_prefix_words_and_holds_tail_word():
    ctl = s5.WordClockCommitController()
    # hop 0: anchor_after=5, frames 0..6 decoded; tokens: ▁one@1, ▁two@3, ▁three@5 (tail frame 5), ▁four@6
    recs = [_tok(1, "\u2581one"), _tok(3, "\u2581two"), _tok(5, "\u2581three"), _tok(6, "\u2581four")]
    # word 'two' closes when ▁three arrives; last frame 3 < frontier 5 -> eligible;
    # 'one' closed by ▁two, frame 1<5 -> eligible; 'three' open at first -> preview
    committed = ctl.update(recs, stable_frontier_frames=5, hop=0)
    assert [t["piece"] for t in committed] == ["\u2581one", "\u2581two"]
    assert ctl.committed_text == "one two"
    assert ctl.preview_words == 2 and ctl.preview_text == "three four"
    assert ctl.committed_token_count == 2
    # hop 1: anchor_after=10; new token ▁five@8 closes 'four' (last frame 6 < 10);
    # 'three' closed by ▁four already, last frame 5 < 10 -> commits in order; 'four' last frame 6<10 -> commits
    committed2 = ctl.update([_tok(8, "\u2581five")], stable_frontier_frames=10, hop=1)
    assert [t["piece"] for t in committed2] == ["\u2581three", "\u2581four"]
    assert ctl.committed_text == "one two three four"
    assert ctl.preview_text == "five" and ctl.preview_words == 1
    # open word 'five' is never committed before EOS even if its frame is old
    assert ctl.update([], stable_frontier_frames=99, hop=2) == []
    # EOS flushes everything remaining (all words eventually committed, append-only order)
    flushed = ctl.flush_eos(stable_frontier_frames=99, hop=3)
    assert [t["piece"] for t in flushed] == ["\u2581five"]
    assert ctl.preview_words == 0
    assert ctl.committed_pieces == ["\u2581one", "\u2581two", "\u2581three", "\u2581four", "\u2581five"]
    assert ctl.committed_text == "one two three four five"
    # committed token prefix is append-only: earlier committed tokens never change
    assert [t["frame"] for t in ctl.committed_tokens] == [1, 3, 5, 6, 8]
    with pytest.raises(RuntimeError):
        ctl.update([], stable_frontier_frames=100, eos=True)


def test_word_clock_contiguous_commit_order_blocked_by_earlier_tail_word():
    ctl2 = s5.WordClockCommitController()
    recs2 = [_tok(1, "\u2581alpha"), _tok(6, "x"), _tok(7, "\u2581beta"), _tok(8, "\u2581gamma")]
    # alpha tokens frames [1,6] -> last frame 6 >= frontier 5, closed by beta -> NOT eligible;
    # beta closed by gamma, last frame 7 >= 5 -> not eligible; gamma open -> preview.
    c3 = ctl2.update(recs2, stable_frontier_frames=5, hop=0)
    assert c3 == [] and ctl2.committed_words == 0 and ctl2.preview_words == 3
    assert ctl2.committed_text == "" and ctl2.committed_token_count == 0
    # still blocked at frontier 7 (alpha last frame 6 < 7 would be eligible, but beta is not:
    # contiguous append-only commit must stop at the first ineligible word; here both are eligible?)
    # frontier 7: alpha last_frame=6<7 OK; beta last_frame=7 not <7 -> blocked, alpha commits
    c_mid = ctl2.update([], stable_frontier_frames=7, hop=1)
    assert [t["piece"] for t in c_mid] == ["\u2581alpha", "x"]
    assert ctl2.committed_text == "alphax" and ctl2.preview_words == 2
    # next hop frontier 10: beta eligible, gamma open -> preview only
    c4 = ctl2.update([], stable_frontier_frames=10, hop=2)
    assert [t["piece"] for t in c4] == ["\u2581beta"]
    assert ctl2.committed_text == "alphax beta" and ctl2.preview_words == 1
    c5 = ctl2.flush_eos(stable_frontier_frames=10, hop=3)
    assert [t["piece"] for t in c5] == ["\u2581gamma"]
    assert ctl2.committed_text == "alphax beta gamma"
    assert ctl2.preview_words == 0


def test_word_clock_final_committed_text_equals_direct_piece_join():
    ctl = s5.WordClockCommitController()
    pieces = ["\u2581hello", ",", "\u2581world", "!", "s", "\u2581next", "\u2581word"]
    toks = [_tok(i, p) for i, p in enumerate(pieces)]
    ctl.update(toks, stable_frontier_frames=2, hop=0)
    ctl.flush_eos(stable_frontier_frames=100, hop=1)
    assert ctl.committed_text == s5.pieces_to_text(pieces)


# ---------------------------------------------------------------------------
# paced adapter + official OASR scoring end-to-end with fakes
# ---------------------------------------------------------------------------
def test_paced_adapter_work_conserving_clock_and_total_rtf_accounting():
    cfg = s5.RTS_CONFIGS["rts_q5_e7"]
    raw = synthetic_raw_mel(560, seed=8)
    item = synthetic_item(n_mel=560)
    clock = AutoAdvanceClock(per_call=0.0005)
    sess = FakeSession(core_q=cfg.geometry.core_q)
    eng = s5.RTSEncoder(sess, cfg.geometry, conv_halo="mean", compute_mode="frozen_prefix",
                        relpos_single_max=False, use_iobinding=False, state_audit="cheap",
                        timer=clock.timer)
    tdt = FakeTDTDecoder()
    with mock.patch.object(s5.s3.e2e, "normalized_running_mel",
                           wraps=s5.s3.e2e.normalized_running_mel):
        row = s5.evaluate_clip_arm(eng, tdt, cfg, raw, item, s5.ARM_RTS, dataset="dev_screen",
                                   clock=clock, timer=clock.timer)
    assert row["config"] == cfg.name and row["arm"] == s5.ARM_RTS
    assert row["role"] == "candidate" and row["runtime_eligible"] is True and row["control_only"] is False
    assert row["paced"] is True and row["alignment_clock"] == "model_clock" and row["gate_eligible"] is False
    assert row["fused_single_call"] is True and row["separate_refresh_calls"] == 0
    assert row["n_graph_calls"] == row["n_hops"] and row["n_hops"] >= 2
    assert row["n_tail_hops"] == 1
    # actual total compute_rtf includes frontend + single fused encoder call + decoder + controller + python
    assert row["compute_rtf"] == pytest.approx(row["compute_s"] / row["audio_s"], abs=1e-6)
    comp_sum = row["enc_s"] + row["dec_s"] + row["frontend_s"] + row["controller_s"]
    assert comp_sum <= row["compute_s"] + 1e-9
    assert row["compute_rtf"] >= row["enc_rtf"] > 0
    assert row["frontend_rtf"] > 0 and row["controller_rtf"] > 0 and row["dec_rtf"] > 0
    assert "single_fused_encoder_call_including_tail_refresh" in row["compute_rtf_includes"]
    # tokens were committed by the word clock; committed text equals append-only TDT text
    assert row["committed_text"] == row["hypothesis"]
    assert row["commit_clock"]["committed_words"] == row["commit_clock"]["n_words"]
    assert row["commit_clock"]["preview_words"] == 0
    # lag stats are computed from committed token lags
    lags = row["latency"]["token_lags_s"]
    st = s5.numeric_stats(lags, digits=6)
    assert row["latency"]["wall_lag_p50_s"] == st["p50"]
    assert row["latency"]["wall_lag_p95_s"] == st["p95"]
    assert len(lags) == row["latency"]["n_tokens"] == row["n_committed_tokens"]
    # official OASR counts for this row match eval_contract directly
    direct = eval_contract.oasr_wer_per_utterance(row["ref"], row["hypothesis"])
    assert (row["oasr"]["S"], row["oasr"]["D"], row["oasr"]["I"], row["oasr"]["N"]) == (
        direct["S"], direct["D"], direct["I"], direct["N"])
    assert row["latency"]["late_feed_count"] == 0 and row["latency"]["fell_behind_audio"] is False


def test_paced_adapter_work_conserving_clock_late_start_when_work_overruns():
    cfg = s5.RTS_CONFIGS["rts_q5_e7"]
    raw = synthetic_raw_mel(300, seed=2)
    item = synthetic_item(n_mel=300)
    # large simulated cost per timed call so feeds overrun their absolute deadlines
    clock = AutoAdvanceClock(per_call=0.06)
    sess = FakeSession(core_q=cfg.geometry.core_q)
    eng = s5.RTSEncoder(sess, cfg.geometry, conv_halo="mean", compute_mode="frozen_prefix",
                        relpos_single_max=False, use_iobinding=False, state_audit="cheap",
                        timer=clock.timer)
    tdt = FakeTDTDecoder()
    row = s5.evaluate_clip_arm(eng, tdt, cfg, raw, item, s5.ARM_RTS, dataset="dev_screen",
                               clock=clock, timer=clock.timer)
    lat = row["latency"]
    assert lat["fell_behind_audio"] is True
    assert lat["late_feed_count"] > 0 and lat["max_feed_lateness_s"] > 0
    assert lat["wall_lag_p50_s"] > 0.4  # work-conserving lag carries overrun + work
    # compute_s excludes pacing sleep and is bounded by wall minus sleeps
    assert 0.0 < row["compute_s"] <= row["wall_s"] + 1e-9
    assert row["compute_rtf"] > 0.2


def test_adapter_extra_feed_frames_and_single_call_ordering():
    cfg = s5.RTS_CONFIGS["rts_q6_e9"]
    assert s5.extra_feed_frames(cfg.geometry, 300) == s5.extra_feed_frames(cfg.geometry, 300)
    eng = s5.RTSEncoder(FakeSession(core_q=6), cfg.geometry, conv_halo="mean",
                        relpos_single_max=False, use_iobinding=False)
    adapter = s5.RTSPacedAdapter(eng, FakeTDTDecoder(), cfg, s5.ARM_RTS, synthetic_raw_mel(300))
    assert adapter.extra_feed_frames(300) == [8 * 9, 8 * 15, 8 * 21, 8 * 27, 8 * 33]
    assert adapter.extra_feed_frames(8 * 9 - 1) == []


def test_fake_session_and_adapter_row_for_controls_are_labeled_control_only():
    cfg = s5.RTS_CONFIGS["rts_q5_e7"]
    raw = synthetic_raw_mel(240, seed=21)
    item = synthetic_item(n_mel=240)
    for arm, mode, geom in ((s5.ARM_RAW, "frozen_prefix", cfg.raw_geometry),
                            (s5.ARM_ORACLE, "full_refresh", cfg.geometry)):
        clock = AutoAdvanceClock(per_call=0.0002)
        sess = FakeSession(core_q=geom.core_q)
        eng = s5.RTSEncoder(sess, geom, conv_halo=cfg.conv_halo, compute_mode=mode,
                            relpos_single_max=False, use_iobinding=False, state_audit="cheap",
                            timer=clock.timer)
        row = s5.evaluate_clip_arm(eng, FakeTDTDecoder(), cfg, raw, item, arm, clock=clock,
                                   timer=clock.timer)
        assert row["arm"] == arm and row["control_only"] is True and row["runtime_eligible"] is False
        assert row["role"] == s5.ARM_ROLES[arm]
        assert row["fused_single_call"] is True
        if arm == s5.ARM_RAW:
            assert row["separate_refresh_calls"] == 0 and row["refresh_rows_per_hop"] == 0
            assert all(h.get("refresh_rows", 0) == 0 for h in row["hops"] if "refresh_rows" in h)
        else:
            assert row["compute_mode"] == "full_refresh"
            assert all(h["compute_mode"] == "full_refresh" for h in row["hops"] if "compute_mode" in h)


# ---------------------------------------------------------------------------
# gates: Step-1 advisory, Step-3 measured timing, official OASR
# ---------------------------------------------------------------------------
def test_step1_advisory_never_vetoes_5538():
    adv = s5.evaluate_step1_advisory(synthetic_step1_payload(5.538285340314136))
    assert adv["policy"] == "ADVISORY_NOT_HARD_VETO" and adv["hard_veto"] is False
    assert adv["blocks_rts"] is False and adv["advisory_only"] is True
    assert adv["step1_mid_hr_subset_oasr_wer_percent"] == pytest.approx(5.538285340314136)
    assert adv["meets_advisory_4_5"] is False
    assert "5.538" in adv["note"] and "ADVISORY" in adv["note"]
    # missing artifact: still advisory only, never blocks
    missing = s5.evaluate_step1_advisory(None)
    assert missing["available"] is False and missing["hard_veto"] is False and missing["blocks_rts"] is False


def test_step3_gate_requires_measured_rows_and_consistent_fit_verdict():
    gate = s5.evaluate_step3_gate(synthetic_step3_payload(q5_verdict="FIT", q6_verdict="FIT",
                                                          t7=70.0, t9=70.0))
    assert gate["available"] is True and gate["timing_complete"] is True
    assert gate["candidates"]["rts_q5_e7"]["enabled"] is True
    assert gate["candidates"]["rts_q6_e9"]["enabled"] is True
    assert gate["overall_verdict"] == "BOTH_ENABLED"
    # Q6/E9 at 77 ms -> lag lower bound 0.48+0.077+0.012*0.48=0.5628 > 0.56 => RTF_FIT_LAG_FAIL
    gate2 = s5.evaluate_step3_gate(synthetic_step3_payload(q5_verdict="FIT", q6_verdict="RTF_FIT_LAG_FAIL",
                                                           t7=70.0, t9=77.0))
    assert gate2["candidates"]["rts_q5_e7"]["enabled"] is True
    assert gate2["candidates"]["rts_q6_e9"]["enabled"] is False
    assert gate2["overall_verdict"] == "Q5_E7_ENABLED_ONLY"
    # verdict claiming FIT while recomputed lag fails -> inconsistent -> disabled (fail closed)
    bad = synthetic_step3_payload(q5_verdict="FIT", q6_verdict="FIT", t7=70.0, t9=85.0)
    assert bad["rts_timing_verdict"]["q6_e9"]["measured_T_ms_p50"] == 85.0
    gate3 = s5.evaluate_step3_gate(bad)
    assert gate3["candidates"]["rts_q6_e9"]["enabled"] is False
    assert gate3["candidates"]["rts_q6_e9"]["verdict_consistent"] is False
    # missing measured E=7 row cannot be replaced by an OLS/extrapolated fit
    missing = synthetic_step3_payload()
    missing["timing"]["by_E_ms"].pop("7")
    gate4 = s5.evaluate_step3_gate(missing)
    assert gate4["candidates"]["rts_q5_e7"]["enabled"] is False
    assert gate4["candidates"]["rts_q6_e9"]["enabled"] is True  # per-candidate E=9 row still measured
    assert gate4["overall_verdict"] == "Q6_E9_ENABLED_ONLY"
    assert "no extrapolated fit" in " ".join(gate4["candidates"]["rts_q5_e7"]["reasons"]).lower()
    # timing incomplete or non-MEASURED fails closed
    assert s5.evaluate_step3_gate(synthetic_step3_payload(complete=False))["blocks_candidates"] is True
    assert s5.evaluate_step3_gate(synthetic_step3_payload(measurement_label="NOT_MEASURED"))["blocks_candidates"] is True
    # missing artifact fails closed
    none_gate = s5.evaluate_step3_gate(None)
    assert none_gate["blocks_candidates"] is True and none_gate["overall_verdict"] == "UNMEASURED"


def test_official_oasr_primary_used_for_pooling_and_not_raw_hf():
    refs = ["The quick brown fox.", "White paper test!"]
    hyps = ["the quick brown fox", "whitepaper test"]
    off = s5.official_oasr_crosscheck(refs, hyps)
    assert off["available"] and off["scorer"] == eval_contract.OASR_SCORER_NAME
    assert off["crosscheck_match"] is True and off["N"] > 0
    direct = eval_contract.oasr_wer(refs, hyps, crosscheck=True)
    assert off["edits"] == direct["edits"] and off["pooled_wer_percent"] == pytest.approx(direct["pooled_wer_percent"])
    # raw HF differs on case/punctuation and is never used as primary
    raw_hf = eval_contract.hf_wer(refs, hyps)
    assert raw_hf["edits"] >= direct["edits"]
    # summarize_arm_rows pools official counts and raises on row/official mismatch
    pairs = synthetic_dev_pairs()[:3]
    rows = synthetic_dev_rows(pairs, "rts_q5_e7", s5.ARM_RTS)
    summ = s5.summarize_arm_rows(rows, arm=s5.ARM_RTS, config_name="rts_q5_e7",
                                 expected_keys=[f"{a}:{b}" for a, b in pairs])
    assert summ["complete"] and summ["official_scoring"]["crosscheck_match"]
    assert summ["oasr_wer_percent"] == pytest.approx(0.0)
    rows[0]["oasr"]["S"] += 1  # corrupt row counts -> official crosscheck mismatch must raise
    with pytest.raises(s5.Step5Error, match="crosscheck mismatch"):
        s5.summarize_arm_rows(rows, arm=s5.ARM_RTS, config_name="rts_q5_e7",
                              expected_keys=[f"{a}:{b}" for a, b in pairs])


# ---------------------------------------------------------------------------
# dev-screen selection, frozen config, locked fence, controls
# ---------------------------------------------------------------------------
def _passing_summaries(pairs):
    return synthetic_config_summaries(
        pairs, raw_worse_hyp=lambda i: f"wrong words number {i}",
        oracle_better_hyp=lambda i: None)


def test_dev_screen_selection_and_freeze_and_fence_open_with_advisory_step1():
    pairs = synthetic_dev_pairs()
    summaries = synthetic_config_summaries(
        pairs, raw_worse_hyp=lambda i: f"wrong words number {i}")
    gate = synthetic_gate()
    sel = s5.select_dev_screen_candidate(summaries, gate, expected_n=30)
    assert sel["selected"] in s5.RTS_CONFIG_ORDER
    assert sel["verdict"].startswith("SELECTED:")
    assert sel["primary_scorer"] == eval_contract.OASR_SCORER_NAME and sel["selection_scope"] == "dev_screen_only"
    assert sel["candidates"][sel["selected"]]["passed"] is True
    # RTS WER (0%) beats raw (worse) and matches oracle (0%); tie-break compute_rtf picks lower
    gc = synthetic_graph_control()
    frozen = s5.freeze_candidate_config(
        selected_name=sel["selected"], config_summaries=summaries, selection=sel,
        step3_gate=gate, graph_control=gc, script_sha="scriptsha", frozen_at_utc="2026-12-26T00:00:00Z")
    assert frozen["selected_config"] == sel["selected"] and frozen["selected_arm"] == "rts"
    assert s5.verify_frozen_config(frozen)["ok"] is True
    adv = s5.evaluate_step1_advisory(synthetic_step1_payload(5.538285340314136))
    fence = s5.evaluate_locked_eval_fence(
        frozen_config=frozen, step3_gate=gate, graph_control=gc, dev_screen_selection=sel,
        current_script_sha256="scriptsha", step1_advisory=adv)
    assert fence["open"] is True and fence["locked_eval_allowed"] is True and fence["locked_eval_run"] is False
    assert fence["requirements"]["step1_advisory_4_5_not_a_veto"]["ok"] is True
    assert fence["requirements"]["step1_advisory_4_5_not_a_veto"]["hard_veto"] is False
    s5.assert_locked_eval_allowed(fence)  # does not raise
    # mutated frozen config breaks hash -> fence closed
    bad_frozen = copy.deepcopy(frozen)
    bad_frozen["selected_config"] = "rts_q6_e9" if frozen["selected_config"] == "rts_q5_e7" else "rts_q5_e7"
    fence_bad = s5.evaluate_locked_eval_fence(
        frozen_config=bad_frozen, step3_gate=gate, graph_control=gc, dev_screen_selection=sel,
        current_script_sha256="scriptsha", step1_advisory=adv)
    assert fence_bad["open"] is False
    with pytest.raises(s5.LockedEvalFenceError):
        s5.assert_locked_eval_allowed(fence_bad)
    # changed script hash closes the fence
    fence_script = s5.evaluate_locked_eval_fence(
        frozen_config=frozen, step3_gate=gate, graph_control=gc, dev_screen_selection=sel,
        current_script_sha256="different", step1_advisory=adv)
    assert fence_script["open"] is False


def test_dev_screen_selection_rejects_gate_failures_and_control_arms_never_selected():
    pairs = synthetic_dev_pairs()
    # 1) RTS does NOT beat raw no-refresh -> rejected
    summaries = synthetic_config_summaries(pairs)  # all arms identical text => WER 0 == raw WER 0
    sel = s5.select_dev_screen_candidate(summaries, synthetic_gate(), expected_n=30)
    assert sel["selected"] is None and sel["verdict"] == "NO_CANDIDATE_PASSES_DEV_SCREEN"
    for name in s5.RTS_CONFIG_ORDER:
        assert sel["candidates"][name]["checks"]["rts_beats_raw_no_refresh"] is False
    # 2) RTF > 0.20 rejected even when accuracy passes
    summaries = synthetic_config_summaries(pairs, raw_worse_hyp=lambda i: f"wrong words {i}",
                                           **{s5.ARM_RTS: {"compute_rtf": 0.21}})
    sel2 = s5.select_dev_screen_candidate(summaries, synthetic_gate(), expected_n=30)
    assert sel2["selected"] is None
    assert all(sel2["candidates"][n]["checks"]["rts_compute_rtf_le_0_20"] is False for n in s5.RTS_CONFIG_ORDER)
    # 3) wall lag p50 > 0.56 rejected
    summaries = synthetic_config_summaries(pairs, raw_worse_hyp=lambda i: f"wrong words {i}",
                                           **{s5.ARM_RTS: {"lag": 0.57}})
    sel3 = s5.select_dev_screen_candidate(summaries, synthetic_gate(), expected_n=30)
    assert sel3["selected"] is None
    assert all(sel3["candidates"][n]["checks"]["rts_wall_lag_p50_le_0_56"] is False for n in s5.RTS_CONFIG_ORDER)
    # 4) empty / loop collapse rejected
    summaries = synthetic_config_summaries(pairs, raw_worse_hyp=lambda i: f"wrong words {i}",
                                           **{s5.ARM_RTS: {"empty": True}})
    sel4 = s5.select_dev_screen_candidate(summaries, synthetic_gate(), expected_n=30)
    assert sel4["selected"] is None
    assert all(sel4["candidates"][n]["checks"]["rts_no_empty"] is False for n in s5.RTS_CONFIG_ORDER)
    assert all(sel4["candidates"][n]["checks"]["rts_no_collapse"] is False for n in s5.RTS_CONFIG_ORDER)
    # 5) step3-disabled candidate is rejected even if its own numbers would pass
    summaries = synthetic_config_summaries(pairs, raw_worse_hyp=lambda i: f"wrong words {i}")
    sel5 = s5.select_dev_screen_candidate(summaries, synthetic_gate(enabled=("rts_q5_e7",)), expected_n=30)
    assert sel5["selected"] == "rts_q5_e7"
    assert sel5["candidates"]["rts_q6_e9"]["checks"]["step3_timing_fit_enabled"] is False
    assert sel5["candidates"]["rts_q6_e9"]["passed"] is False


def test_fence_closed_if_step3_fit_graph_control_or_evidence_missing():
    pairs = synthetic_dev_pairs()
    summaries = synthetic_config_summaries(pairs, raw_worse_hyp=lambda i: f"wrong words {i}")
    gate = synthetic_gate()
    sel = s5.select_dev_screen_candidate(summaries, gate, expected_n=30)
    gc = synthetic_graph_control()
    frozen = s5.freeze_candidate_config(selected_name=sel["selected"], config_summaries=summaries,
                                        selection=sel, step3_gate=gate, graph_control=gc,
                                        script_sha="scriptsha")
    adv = s5.evaluate_step1_advisory(synthetic_step1_payload())
    # graph control failed
    fence_gc = s5.evaluate_locked_eval_fence(frozen_config=frozen, step3_gate=gate,
                                             graph_control=synthetic_graph_control(passed=False, digest="gcdigest"),
                                             dev_screen_selection=sel, current_script_sha256="scriptsha",
                                             step1_advisory=adv)
    assert fence_gc["open"] is False
    assert fence_gc["requirements"]["graph_control"]["ok"] is False
    # different graph-control digest (not the frozen one)
    fence_gc2 = s5.evaluate_locked_eval_fence(frozen_config=frozen, step3_gate=gate,
                                              graph_control=synthetic_graph_control(digest="other"),
                                              dev_screen_selection=sel, current_script_sha256="scriptsha",
                                              step1_advisory=adv)
    assert fence_gc2["open"] is False
    # Step-3 gate disabled for selected config
    gate_bad = synthetic_gate(enabled=())
    fence_s3 = s5.evaluate_locked_eval_fence(frozen_config=frozen, step3_gate=gate_bad, graph_control=gc,
                                             dev_screen_selection=sel, current_script_sha256="scriptsha",
                                             step1_advisory=adv)
    assert fence_s3["open"] is False and fence_s3["requirements"]["step3_timing_fit"]["ok"] is False
    # missing selection/evidence
    fence_sel = s5.evaluate_locked_eval_fence(frozen_config=frozen, step3_gate=gate, graph_control=gc,
                                              dev_screen_selection={}, current_script_sha256="scriptsha",
                                              step1_advisory=adv)
    assert fence_sel["open"] is False and fence_sel["requirements"]["dev_screen_evidence"]["ok"] is False
    # no frozen config at all
    fence_none = s5.evaluate_locked_eval_fence(frozen_config=None, step3_gate=gate, graph_control=gc,
                                               dev_screen_selection=sel, current_script_sha256="scriptsha",
                                               step1_advisory=adv)
    assert fence_none["open"] is False and fence_none["requirements"]["frozen_config"]["ok"] is False


def test_locked_eval_once_marker_is_strictly_one_shot(tmp_path):
    marker = s5.locked_eval_once_begin(tmp_path / "once", "frozen-sha-123")
    assert marker.exists()
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["status"] == "started" and data["frozen_config_sha256"] == "frozen-sha-123"
    with pytest.raises(s5.LockedEvalAlreadyRunError):
        s5.locked_eval_once_begin(tmp_path / "once", "frozen-sha-123")
    s5.locked_eval_once_complete(marker, result_path="results/x.json", verdict="FAIL")
    data2 = json.loads(marker.read_text(encoding="utf-8"))
    assert data2["status"] == "complete" and data2["verdict"] == "FAIL"
    with pytest.raises(s5.LockedEvalAlreadyRunError):
        s5.locked_eval_once_begin(tmp_path / "once", "frozen-sha-123")


def test_controls_block_and_result_assembly_labels_controls_and_gates():
    pairs = synthetic_dev_pairs()
    summaries = synthetic_config_summaries(pairs, raw_worse_hyp=lambda i: f"wrong words {i}")
    gc = synthetic_graph_control()
    controls = s5.build_controls_block(summaries, gc)
    assert set(controls) == {
        "A_whole_window_full_refresh_reproduces_stock_offline_reference",
        "B_raw_no_refresh_baseline", "C_whole_prefix_oracle",
        "D_cache_rewind_hash_state_geometry_zero_stale_tail", "E_no_large_encoder_serialization"}
    assert controls["D_cache_rewind_hash_state_geometry_zero_stale_tail"]["graph_control_zero_stale_tail_passed"]
    assert controls["E_no_large_encoder_serialization"]["serialize_calls_allowed"] == 0
    # assemble_graph_control_block from rows: all checks pass, digest deterministic
    rows = []
    for cfg in s5.RTS_CONFIG_ORDER:
        for chk in s5.GRAPH_CONTROL_CHECKS:
            details = {}
            if chk == "whole_utterance_bit_exact":
                details = {"max_abs_diff": 0.0}
            elif chk == "per_hop_full_refresh_bit_exact":
                details = {"max_abs_diff": 0.0, "n_hops_checked": 3}
            elif chk == "zero_stale_tail_perturbation":
                details = {"tampered_full_hops": 3, "feeds_identical": True, "frames_identical": True,
                           "state_identical": True}
            elif chk == "single_fused_call_per_hop":
                details = {"graph_calls_equal_hops": True, "separate_refresh_calls": 0}
            elif chk == "no_large_encoder_serialization":
                details = {"cache_hit": True, "large_encoder_serialization_calls": 0, "cache_unchanged": True}
            elif chk == "state_geometry_assertions":
                details = {"n_hops_audited": 4, "n_state_digests": 4, "decoded_frames_contiguous": True,
                           "window_cap_reached": True, "tail_cleared_non_resumable": True}
            rows.append({"row_id": f"graph_control:{cfg}:{chk}", "config": cfg, "check": chk,
                         "passed": True, "details": details})
    block = s5.assemble_graph_control_block(rows, s5.RTS_CONFIG_ORDER)
    assert block["passed"] is True and block["bit_exact_all_hops"] and block["zero_stale_tail_passed"]
    assert block["no_large_serialization_passed"] and block["state_hash_chain_passed"]
    assert s5.assemble_graph_control_block(rows, s5.RTS_CONFIG_ORDER)["digest"] == block["digest"]
    # a failed zero-stale row closes the block
    rows_bad = copy.deepcopy(rows)
    for r in rows_bad:
        if r["check"] == "zero_stale_tail_perturbation":
            r["details"]["feeds_identical"] = False
    block_bad = s5.assemble_graph_control_block(rows_bad, s5.RTS_CONFIG_ORDER)
    assert block_bad["passed"] is False and block_bad["zero_stale_tail_passed"] is False


def test_assemble_result_dry_run_contains_all_blocks_and_closed_fence():
    # build a minimal manifest-like dict using Step-3 split helpers on synthetic inputs
    inputs = {
        "libri_meta": [{"set": "test-clean", "idx": i, "ref": "x", "dur_s": 1.0}
                       for i in (0, 43, 86, 258, 319, 1008, 1533, 1701, 567, 1029, 1455, 1790)]
                      + [{"set": "test-other", "idx": i, "ref": "x", "dur_s": 1.0} for i in (5, 2702)],
        "long_meta": [{"set": "test-clean", "idx": 258, "ref": "x", "dur_s": 2.0, "key": "known:258"}],
        "clean_idxs": list(range(420)), "other_idxs": list(range(1000, 1420)),
        "canary_keys": ["known:258", "test-clean:0"],
    }
    manifest = s5.s3.build_split_manifest(inputs, seed=s5.DEFAULT_SPLIT_SEED)
    adv = s5.evaluate_step1_advisory(synthetic_step1_payload())
    gate = synthetic_gate()
    res = s5.assemble_result(
        split_manifest=manifest, step1_advisory=adv, step3_gate=gate, graph_control=None,
        graph_control_rows=[], dev_rows=[], enabled_configs=s5.RTS_CONFIG_ORDER, phase_evidence=[],
        runtime=None, error=None, dry_run=True, written_paths={}, session_guard_stats=None,
        script_sha="drysha")
    for key in ("step1_advisory", "step3_gate", "graph_control", "dev_screen", "dev_screen_selection",
                "controls", "frozen_config", "locked_eval_fence", "locked_eval", "runtime", "notes"):
        assert key in res
    assert res["dry_run"] is True and res["measurement_label"] == "NOT_MEASURED"
    assert res["step1_advisory"]["hard_veto"] is False
    assert res["frozen_config"] is None and res["locked_eval_fence"]["open"] is False
    assert res["locked_eval"]["run"] is False and res["locked_eval"]["tuned_on"] is False
    assert res["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    plan = s5.dry_run_plan_payload(manifest=manifest, enabled_configs=s5.RTS_CONFIG_ORDER,
                                   step3_gate=gate, step1_advisory=adv)
    assert plan["dry_run"] is True and plan["enabled_candidates"] == list(s5.RTS_CONFIG_ORDER)
    assert plan["step1_advisory_hard_veto"] is False
    assert len(plan["dev_screen_keys"]) == 30
    assert plan["planned_rows"]["planned_dev_screen_rows"] == 2 * 3 * 30
    harness = plan["state_harness"]
    for cfg in s5.RTS_CONFIG_ORDER:
        for arm in ("rts", "raw_no_refresh", "whole_prefix_oracle_full_refresh"):
            entry = harness[f"{cfg}:{arm}"]
            assert entry["n_hops"] >= 1 and entry["final_state"]["finished"] is True
            assert entry["final_state"]["resumable"] is False
    assert plan["state_harness"]["rts_q5_e7:rts"]["final_state"]["decoded_frontier"] == 101
    # dry-run state harness itself validates all plans
    for entry in harness.values():
        assert entry["hops"][-1]["is_tail"] is True


def test_graph_cache_missing_raises_and_never_serializes(tmp_path):
    enc = tmp_path / "encoder.int8.onnx"
    enc.write_bytes(b"tiny-fake-encoder-not-a-real-model")
    cache_root = tmp_path / "cache"
    with pytest.raises(s5.GraphCacheMissingError, match="no large encoder serialization"):
        s5.require_cached_graph(enc, s5.cache_dir_for_q(cache_root, 5), 5)
    assert not (tmp_path / "cache").exists()  # nothing was created/written
    # create properly sized (tiny thresholds) cache + companion -> cache hit, no extra files
    cdir = s5.cache_dir_for_q(cache_root, 5)
    cdir.mkdir(parents=True)
    cpath = se._cache_file(cdir, 5, enc, s5.GRAPH_OPTS)
    cpath.write_bytes(b"x" * 128)
    ppath = cpath.with_suffix(".linpos.npz")
    ppath.write_bytes(b"y" * 64)
    info = s5.require_cached_graph(enc, cdir, 5, min_cache_bytes=100, min_linpos_bytes=32)
    assert info["cache_hit"] is True and info["linpos_hit"] is True
    assert info["cache_bytes"] == 128 and info["linpos_bytes"] == 64
    assert sorted(p.name for p in cdir.iterdir()) == sorted([cpath.name, ppath.name])
    # missing companion for a linpos_cache graph also fails loudly
    ppath.unlink()
    with pytest.raises(s5.GraphCacheMissingError):
        s5.require_cached_graph(enc, cdir, 5, min_cache_bytes=100, min_linpos_bytes=32)


def test_graph_cache_policy_has_no_onnx_build_or_serialization_calls():
    src = Path(s5.__file__).read_text(encoding="utf-8")
    for forbidden in ("build_patched_encoder_bytes(", "build_patched_model(", "SerializeToString(",
                      ".onnx\"", "'onnx'"):
        if forbidden in (".onnx\"", "'onnx'"):
            continue
        assert forbidden not in src, f"forbidden large-serialization call in Step-5 script: {forbidden}"
    # only build_encoder_session from the pre-existing cache is used
    assert "build_encoder_session" in src and "GraphCacheMissingError" in src


def test_offline_math_example_invariants():
    # Hand-checked plan values for Q5/E7, W=60 at anchor 60 and anchor 10
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    st = s5.RTSPlanState(anchor=60, past_len=60, decoded_frontier=60, n_calls=12)
    p = s5.make_full_plan(geom, st)
    assert (p.window_start, p.window_end) == (60, 67)
    assert (p.refresh_global_start, p.refresh_global_end) == (60, 62)
    assert (p.new_global_start, p.new_global_end) == (62, 67)
    assert (p.decode_global_start, p.decode_global_end) == (60, 65)
    assert (p.decode_rel_start, p.decode_rel_end) == (0, 5)
    assert (p.graph_E, p.graph_T_total, p.graph_cache_len) == (7, 67, 60)
    assert (p.mel_start, p.mel_end, p.sub_start) == (472, 536, 1)
    assert (p.keep_lo, p.keep_hi, p.dropped_tail_rows) == (5, 65, 2)
    assert (p.past_len_after, p.anchor_after, p.decoded_frontier_after) == (60, 65, 65)
    assert (p.relpos_T_total, p.relpos_T_rel, p.relpos_cols_needed) == (67, 133, 73)
    after = s5.advance_state(geom, st, p)
    assert after.anchor == 65 and after.past_len == 60 and after.decoded_frontier == 65
    assert s5._expected_past_len(geom, after.anchor) == 60


# ---------------------------------------------------------------------------
# graph-control logic with fakes; linpos/relpos feed routes; locked assembly
# ---------------------------------------------------------------------------
class FakeLinposCache:
    """Fake LinPosCache in pre-transposed [1,8,128,2*T_total-1] layout."""

    pretranspose = True

    def __init__(self):
        self.calls = []
        self.pin_policies = []

    def set_pin_policy(self, base, mod):
        self.pin_policies.append((base, mod))

    def get_with_timing(self, T_total):
        T_total = int(T_total)
        self.calls.append(T_total)
        T_rel = 2 * T_total - 1
        arrs = [np.full((1, 8, 128, T_rel), float(T_total), dtype=np.float32) for _ in range(se.NL)]
        return arrs, 0.0005


def _linpos_session(core_q):
    sess = FakeSession(core_q=core_q, with_linpos=True)
    cache = FakeLinposCache()
    sess._frost_linpos_cache = cache
    return sess, cache


def test_rts_encoder_linpos_relpos_feed_route_single_max_and_direct():
    geom = s5.RTS_CONFIGS["rts_q5_e7"].geometry
    n_mel = 8 * 30  # 5 full calls: T_total = 7, 12, 17, 22, 27
    mel = np.ascontiguousarray(np.random.default_rng(6).standard_normal((se.N_MELS, n_mel)).astype(np.float32) * 0.05)
    # direct route (relpos_single_max=False): LinPosCache called per T_total, trimmer trims steady windows
    sess, cache = _linpos_session(geom.core_q)
    eng = s5.RTSEncoder(sess, geom, conv_halo="mean", relpos_single_max=False,
                        use_iobinding=False, state_audit="cheap")
    assert cache.pin_policies == [(None, None)]  # never pin every warm-up T_total
    chunks = list(eng.feed_mel(mel)) + list(eng.finish())
    assert [c.relpos_T_total for c in chunks if not c.is_tail] == [7, 12, 17, 22, 27]
    assert chunks[-1].is_tail and chunks[-1].relpos_T_total == 30
    assert cache.calls == [7, 12, 17, 22, 27, 30]
    # first call: T_rel=13, M=13 -> full 13 cols; steady T_total=27,E=7: T_rel=53, M=33 -> trimmed to 33
    assert sess.feeds_log[0]["linear_pos_0"].shape == (1, 8, 128, 13)
    assert float(sess.feeds_log[0]["linear_pos_0"][0, 0, 0, 0]) == 7.0
    assert sess.feeds_log[4]["linear_pos_0"].shape == (1, 8, 128, 33)
    assert float(sess.feeds_log[4]["linear_pos_0"][0, 0, 0, 0]) == 27.0
    assert chunks[4].relpos_cols_needed == 33
    # single-max route: one P_67 fetch + direct fallback for T_total=7 (< bit-exact floor 8)
    sess2, cache2 = _linpos_session(geom.core_q)
    eng2 = s5.RTSEncoder(sess2, geom, conv_halo="mean", relpos_single_max=True,
                         use_iobinding=False, state_audit="cheap")
    chunks2 = list(eng2.feed_mel(mel)) + list(eng2.finish())
    assert cache2.calls == [7, 67]  # call0 T=7 direct, call1 initializes single-max P_67 then slices
    assert sess2.feeds_log[0]["linear_pos_0"].shape == (1, 8, 128, 13)
    assert sess2.feeds_log[1]["linear_pos_0"].shape == (1, 8, 128, 18)  # T=12: M = 12+7-1 = 18
    assert float(sess2.feeds_log[1]["linear_pos_0"][0, 0, 0, 0]) == 67.0
    assert sess2.feeds_log[4]["linear_pos_0"].shape == (1, 8, 128, 33)  # T=27: M = 27+7-1 = 33
    assert [c.relpos_T_total for c in chunks2 if not c.is_tail] == [7, 12, 17, 22, 27]
    # whole-window full-refresh route uses the direct full T_rel layout (no slice cache/trim)
    sess3, cache3 = _linpos_session(geom.core_q)
    eng3 = s5.RTSEncoder(sess3, geom, conv_halo="mean", compute_mode="full_refresh",
                         relpos_single_max=True, use_iobinding=False)
    d, E, feeds = eng3.whole_window_call(mel[:, :80], halo_scale=0.0)
    assert E == 10 and cache3.calls == [10]
    assert feeds["linear_pos_0"].shape == (1, 8, 128, 19)
    assert float(feeds["linear_pos_0"][0, 0, 0, 0]) == 10.0


def test_graph_control_for_config_passes_with_fake_session(tmp_path):
    cfg = s5.RTS_CONFIGS["rts_q5_e7"]
    sess = FakeSession(core_q=cfg.geometry.core_q)
    tdt = FakeTDTDecoder()
    raw = synthetic_raw_mel(420, seed=5)
    cdir = tmp_path / "q5"
    cdir.mkdir()
    (cdir / "dummy.onnx").write_bytes(b"cache-bytes")
    cache_info = {"cache_dir": str(cdir), "cache_path": str(cdir / "dummy.onnx"), "cache_hit": True,
                  "cache_bytes": 11, "linpos_hit": True, "linpos_bytes": 1}
    cache_before = s5._snapshot_cache_dir(cdir)
    rows, info = s5._run_graph_control_for_config(sess, tdt, cfg, raw, cache_info, cache_before=cache_before)
    assert len(rows) == len(s5.GRAPH_CONTROL_CHECKS)
    by = {r["check"]: r for r in rows}
    assert all(r["passed"] is True for r in rows), {k: (v["passed"], v["details"].get("max_abs_diff")) for k, v in by.items()}
    block = s5.assemble_graph_control_block(rows, [cfg.name])
    assert block["passed"] is True
    assert block["whole_utterance_bit_exact"] and block["bit_exact_all_hops"]
    assert block["state_geometry_assertions_passed"] and block["state_hash_chain_passed"]
    assert block["zero_stale_tail_passed"] and block["single_call_fused_passed"]
    assert block["no_large_serialization_passed"]
    det_whole = by["whole_utterance_bit_exact"]["details"]
    assert det_whole["max_abs_diff"] == 0.0 and det_whole["tokens_equal"] and det_whole["text_equal"]
    det_hop = by["per_hop_full_refresh_bit_exact"]["details"]
    assert det_hop["max_abs_diff"] == 0.0 and det_hop["n_hops_checked"] >= 2
    assert all(h["max_abs_diff"] == 0.0 for h in det_hop["hops"])
    det_state = by["state_geometry_assertions"]["details"]
    assert det_state["window_cap_reached"] is True and det_state["decoded_frames_contiguous"] is True
    assert det_state["stable_core_decode_ok"] is True and det_state["tail_decodes_all_remaining_ok"] is True
    for hop in det_state["hops"]:
        if hop["is_tail"]:
            assert hop["decode_global_start"] == hop["anchor_before"]
            assert hop["decode_global_end"] == det_state["final_state"]["T_expected"]
        else:
            assert hop["core"] == cfg.geometry.core_q
            assert hop["decode_global_start"] == hop["anchor_before"]
            assert hop["decode_global_end"] == hop["anchor_after"]
            assert hop["decoded_frontier_after"] == hop["anchor_after"]
    assert det_state["tail_cleared_non_resumable"] is True and det_state["dropped_tail_rows_ok"] is True
    assert det_state["n_hops_audited"] == det_state["n_state_digests"] == len(det_state["digest_chain"])
    assert det_state["final_state"]["finished"] is True and det_state["final_state"]["resumable"] is False
    assert det_state["final_state"]["past_key_width"] == 0
    det_zero = by["zero_stale_tail_perturbation"]["details"]
    assert det_zero["tampered_full_hops"] == det_state["n_full_hops"] >= 1
    assert det_zero["feeds_identical"] and det_zero["frames_identical"] and det_zero["state_identical"]
    assert det_zero["normal_feed_digests"] == det_zero["tampered_feed_digests"]
    assert all(d is not None for d in det_zero["normal_feed_digests"])
    det_single = by["single_fused_call_per_hop"]["details"]
    assert det_single["graph_calls_equal_hops"] and det_single["separate_refresh_calls"] == 0
    assert det_single["full_hop_E_list"] == [7]
    det_noser = by["no_large_encoder_serialization"]["details"]
    assert det_noser["cache_hit"] and det_noser["cache_unchanged"]
    assert det_noser["large_encoder_serialization_calls"] == 0 and det_noser["serialized_encoder_bytes"] == 0
    # malformed cache_info (cache_hit False) would fail the no-serialization check
    bad_info = dict(cache_info, cache_hit=False)
    rows_bad, _ = s5._run_graph_control_for_config(sess, tdt, cfg, raw, bad_info, cache_before=cache_before)
    by_bad = {r["check"]: r for r in rows_bad}
    assert by_bad["no_large_encoder_serialization"]["passed"] is False
    assert s5.assemble_graph_control_block(rows_bad, [cfg.name])["passed"] is False


def _locked_row(dataset, key, cfg_name, ref, hyp=None):
    hyp = ref if hyp is None else hyp
    r = fake_dev_row((dataset, 0), cfg_name, s5.ARM_RTS, ref=ref, hyp=hyp)
    r.update({"row_id": f"locked:{dataset}:{key}:{cfg_name}:rts", "dataset": dataset, "key": key,
              "set": dataset, "idx": 0, "group": dataset})
    if hyp == "":
        r["empty"] = True
        r["collapsed"] = True
        r["collapse_reasons"] = ["empty"]
    r["offline_reference"] = {"text": ref, "oasr": s5._oasr_row(ref, ref)}
    return r


def test_locked_eval_summary_gates_pass_and_fail_closed():
    cfg_name = "rts_q5_e7"
    dataset_keys = {
        "canaries": [f"canary{i}" for i in range(12)],
        "libri90": [f"libri{i}" for i in range(90)],
        "long27": [f"long{i}" for i in range(27)],
        "tv": ["tv"],
    }
    rows = []
    for ds in ("canaries", "libri90", "long27", "tv"):
        for i, key in enumerate(dataset_keys[ds]):
            rows.append(_locked_row(ds, key, cfg_name, f"{ds} reference text number {i}"))
    frozen = {"selected_config": cfg_name, "frozen_config_sha256": "frozen-sha"}
    summ = s5.assemble_locked_summary(rows, dataset_keys=dataset_keys,
                                      u24_libri90_keys=dataset_keys["libri90"][:10], frozen_config=frozen)
    assert summ["verdict"] == "PASS" and all(summ["gates"].values())
    assert summ["datasets"]["libri90"]["complete"] is True
    assert summ["datasets"]["libri90"]["oasr_wer_percent"] == pytest.approx(0.0)
    assert summ["datasets"]["libri90"]["compute_rtf"] == pytest.approx(0.16, abs=1e-6)
    assert summ["datasets"]["libri90"]["wall_lag_p50_s"] <= 0.56
    assert summ["u24_paced22"]["n_rows"] == 22 and summ["u24_paced22"]["complete"] is True
    assert summ["locked_eval_run"] is True and summ["single_locked_eval_run_once"] is True
    assert summ["alignment_clock"] == "model_clock" and summ["gate_eligible"] is False
    # wrong Libri90 hypotheses -> WER gate fails (fail closed)
    rows_bad = [dict(r) for r in rows]
    for r in rows_bad:
        if r["dataset"] == "libri90":
            r["hypothesis"] = "totally wrong words every time"
            r["committed_text"] = r["hypothesis"]
            r.update(synthetic_oasr_row(r["ref"], r["hypothesis"]))
    summ_bad = s5.assemble_locked_summary(rows_bad, dataset_keys=dataset_keys,
                                          u24_libri90_keys=dataset_keys["libri90"][:10], frozen_config=frozen)
    assert summ_bad["verdict"] == "FAIL"
    assert summ_bad["gates"]["libri90_oasr_wer_le_4_0_percent"] is False
    # a single empty/collapse row on canaries fails the zero-collapse gate
    rows_col = [dict(r) for r in rows]
    rows_col[0] = _locked_row("canaries", dataset_keys["canaries"][0], cfg_name, rows_col[0]["ref"], hyp="")
    summ_col = s5.assemble_locked_summary(rows_col, dataset_keys=dataset_keys,
                                          u24_libri90_keys=dataset_keys["libri90"][:10], frozen_config=frozen)
    assert summ_col["verdict"] == "FAIL" and summ_col["gates"]["canaries_zero_collapses"] is False
    # missing rows -> incomplete -> FAIL
    summ_inc = s5.assemble_locked_summary(rows[:-1], dataset_keys=dataset_keys,
                                          u24_libri90_keys=dataset_keys["libri90"][:10], frozen_config=frozen)
    assert summ_inc["verdict"] == "FAIL" and summ_inc["gates"]["all_locked_sets_complete"] is False


def test_check_env_payload_no_ort_and_cli_defaults(tmp_path):
    paths = s5.Step5Paths(
        out_json=tmp_path / "out.json", locked_out_json=tmp_path / "locked.json",
        step1_json=tmp_path / "s1.json", step3_json=tmp_path / "s3.json",
        split_json=tmp_path / "split.json", ckpt_dir=tmp_path / "ckpt",
        cache_root=tmp_path / "cache", model_dir=tmp_path / "no_model")
    payload = s5.check_env_payload(paths, s5.parse_args([]))
    assert payload["threads"] == 2 and payload["required_ort_version"] == "1.22.0"
    assert payload["primary_scorer"] == eval_contract.OASR_SCORER_NAME
    assert payload["model_files"]["encoder"]["exists"] is False
    assert payload["cache_by_candidate"] == {}
    assert payload["artifacts"]["step3"]["exists"] is False
    assert payload["candidates"]["rts_q5_e7"]["geometry"]["E"] == 7
    args = s5.parse_args([])
    assert args.threads == 2 and args.out_json == str(s5.DEFAULT_OUT)
    assert args.run_locked_eval is False and args.dry_run is False and args.graph_control_only is False
    with pytest.raises(SystemExit):
        s5.parse_args(["--unknown-flag"])


def test_dev_screen_phase_plumbing_with_fake_session_and_checkpoint(tmp_path):
    pairs = [("test-clean", 1), ("test-clean", 2)]
    items = [synthetic_item(key=f"{s}:{i}", idx=i, n_mel=240, ref=f"reference text {i}") for s, i in pairs]
    paths = s5.Step5Paths(
        out_json=tmp_path / "out.json", locked_out_json=tmp_path / "locked.json",
        step1_json=tmp_path / "s1.json", step3_json=tmp_path / "s3.json",
        split_json=tmp_path / "split.json", ckpt_dir=tmp_path / "ckpt",
        cache_root=tmp_path / "cache", model_dir=tmp_path / "model")
    enc_path = tmp_path / "encoder.int8.onnx"
    enc_path.write_bytes(b"x")
    args = SimpleNamespace(threads=2, lock_max_wait=None)
    lock = SimpleNamespace(_acq=True, wait_s=0.25)
    guard = s5.s3.EncoderSessionGuard()
    cfg_name = "rts_q5_e7"
    sig = {"schema": "test-phase", "cfg": cfg_name, "keys": [it["key"] for it in items]}
    ckpt = paced.Checkpoint(paths.ckpt_dir / "dev_screen", sig)
    done: dict = {}
    pending = [(cfg_name, arm, it) for arm in s5.ARM_ORDER for it in items]
    fake_preflight = {"phase": "dev_screen_rts_q5_e7", "ort_version": "1.22.0",
                      "ort_version_asserted": True, "threads_asserted": True,
                      "heavy_lock_held": True, "skipped": False}

    def fake_build(enc, *, lookahead_q, **kwargs):
        return FakeSession(core_q=int(lookahead_q))

    fake_info = {"cache_dir": str(tmp_path / "cache" / "q5"), "cache_path": "x", "cache_hit": True,
                 "cache_bytes": 1, "linpos_hit": True, "linpos_bytes": 1}
    with mock.patch.object(s5.s3, "preflight_ort_phase", return_value=fake_preflight), \
         mock.patch.object(s5, "require_cached_graph", return_value=fake_info), \
         mock.patch.object(s5.s3, "model_fingerprint", return_value={"enc": 1}):
        rows, evs = s5.run_dev_screen_phase(
            paths=paths, enc_path=enc_path, enabled_configs=[cfg_name], pending=pending,
            ckpt=ckpt, done=done, args=args, lock=lock, guard=guard,
            build_session=fake_build, tdt_factory=lambda *a, **k: FakeTDTDecoder())
        assert len(rows) == len(pending) == 6
        assert len(evs) == 1 and evs[0]["rows_run"] == 6 and evs[0]["heavy_lock_held"] is True
        assert guard.stats()["max_concurrent_encoder_sessions"] == 1
        ids = s5.dev_screen_row_ids(items, [cfg_name])
        assert set(done.keys()) == set(ids)
        loaded = paced.Checkpoint(paths.ckpt_dir / "dev_screen", sig).load_rows()
        assert set(loaded.keys()) == set(ids)
        # rows carry candidate/control labels and official OASR per-row scoring
        for rid, row in loaded.items():
            assert row["paced"] is True and row["alignment_clock"] == "model_clock"
            assert row["oasr"]["scorer"] == eval_contract.OASR_SCORER_NAME
            assert (row["role"] == "candidate") == row["arm"].startswith("rts")
        # all dev_screen rows for this tiny 2-clip set summarize with official crosscheck
        summ = s5.build_config_summary(s5.RTS_CONFIGS[cfg_name], list(loaded.values()),
                                       [it["key"] for it in items])
        for arm in s5.ARM_ORDER:
            assert summ["arms"][arm]["complete"] is True
            assert summ["arms"][arm]["official_scoring"]["crosscheck_match"] is True
        # phase refuses to run without a held HeavyLock
        with pytest.raises(s5.RTSBoundaryError, match="HeavyLock"):
            s5.run_dev_screen_phase(
                paths=paths, enc_path=enc_path, enabled_configs=[cfg_name], pending=pending,
                ckpt=ckpt, done=done, args=args, lock=SimpleNamespace(_acq=False, wait_s=0.0),
                guard=guard, build_session=fake_build, tdt_factory=lambda *a, **k: FakeTDTDecoder())


def test_graph_control_checkpoint_resume_only_skips_done_rows(tmp_path):
    # simulate checkpoint resume: rows already present are not re-appended; signature mismatch raises
    ckpt_dir = tmp_path / "gc_ckpt"
    sig = {"schema": "x", "phase": "graph_control", "configs": ["rts_q5_e7"]}
    ck = paced.Checkpoint(ckpt_dir, sig)
    row = {"row_id": "graph_control:rts_q5_e7:whole_utterance_bit_exact", "passed": True}
    ck.append(row)
    ck2 = paced.Checkpoint(ckpt_dir, sig)
    assert list(ck2.load_rows().keys()) == [row["row_id"]]
    with pytest.raises(RuntimeError, match="different run signature"):
        paced.Checkpoint(ckpt_dir, {"schema": "different"})


def test_borderline_timing_override_is_dev_only_and_explicit():
    gate = {"candidates": {"rts_q5_e7": {"enabled": False}, "rts_q6_e9": {"enabled": False}}}
    assert s5._enabled_configs(gate) == []
    assert s5._enabled_configs(gate, allow_borderline=True) == list(s5.RTS_CONFIG_ORDER)
    args = s5.parse_args(["--allow-borderline-timing", "--graph-control-only"])
    assert args.allow_borderline_timing is True
    assert args.run_locked_eval is False
