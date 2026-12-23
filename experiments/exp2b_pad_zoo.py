#!/usr/bin/env python3
"""Exp 2B -- non-trained conv-right-pad zoo + hybrid mask manifest at ``A=6``.

Runnable today (using only existing engine/graph options):

* ``zero_pad``: ``conv_halo='none'`` / ``halo_scale=0``;
* ``window_mean``: existing ``conv_halo`` graph / ``halo_scale=1``;
* ``U24`` A=24 clean-spine control and exact commit-parity fields.

The remaining pre-registered variants are explicit **BLOCKED** manifest entries,
not silent mean-halo aliases.  They need graph surgery that this task deliberately
does not implement.  The file also provides pure-numpy Step-1 right-pad and
saved-activation depthwise-conv MSE screening (``--preflight-only --mse-npz``).

NPZ screening contract, one set per layer ``k``::

    where_out_k       [C, E]     real GLU-conv input window (no right pad)
    conv_state_k      [C, 4]     four left depthwise-conv state frames
    depthwise_weight_k[C, 9] or [C, 1, 9]  cross-correlation kernel
    reference_tail_k  [C, 4]     depthwise outputs for the last four real
                                 positions with the true future available

The MSE ratio is pooled over layers as ``MSE(variant)/MSE(zero_pad)``.  A ratio
``<=0.72`` passes the plan's numerical screen; hybrid and layer-restricted halo
variants are exempt because they target coherence rather than local conv MSE.
No ONNX transform, ORT inference, model load or heavy lock is used by preflight.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import stateful_encoder as se  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402
from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2a_tailpad as e2a  # noqa: E402

EXPERIMENT_ID = "exp2b_conv_right_pad_zoo_q16_a6"
MSE_GATE = 0.72
DAMPED_ALPHA = (0.75, 0.50, 0.25, 0.0)
RUNNABLE = ("zero_pad", "window_mean")
ALL_VARIANTS = (
    "zero_pad", "window_mean", "reflect_pad", "damped_repeat",
    "halo_mask_tail4_l18_23", "halo_l0_5", "halo_l6_11", "halo_l0_11",
)

BLOCKED_REASONS = {
    "reflect_pad": (
        "BLOCKED graph transform missing: conv_halo hard-wires ReduceMean+Concat four identical mean frames. "
        "reflect_pad needs per-layer Gather/reverse of where_out[E-1,E-2,E-3,E-4]; halo_scale cannot express it."),
    "damped_repeat": (
        "BLOCKED graph transform missing: conv_halo exposes one global scalar and four identical means. "
        "damped_repeat needs last-frame Gather plus position-specific alpha=[.75,.5,.25,0] interpolation."),
    "halo_mask_tail4_l18_23": (
        "BLOCKED layer-specific attention transform missing: the single attn_mask applies all 24 layers and "
        "hide_lookahead_keys masks every lookahead key after core, not only the final four real lookahead keys "
        "at L18..23. DEFAULT_GRAPH_OPTS also contains nomask, which removed those mask consumers. Rebuilding "
        "without nomask is necessary but still insufficient; six layer-restricted tail-4 masks are required."),
    "halo_l0_5": (
        "BLOCKED graph transform missing: per-layer halo routing is unavailable; halo_scale is one scalar shared "
        "by all 24 ReduceMean/Concat branches. L0..5-only halo needs six independent scales or a per-layer "
        "scale vector and zero at L6..23."),
    "halo_l6_11": (
        "BLOCKED graph transform missing: per-layer halo routing is unavailable; halo_scale is one scalar shared "
        "by all 24 branches. L6..11-only halo needs a new layer-selective transform, not a runner halo mode."),
    "halo_l0_11": (
        "BLOCKED graph transform missing: per-layer halo routing is unavailable; halo_scale is one scalar shared "
        "by all 24 branches. L0..11-only halo needs a new layer-selective transform, not a runner halo mode."),
}


def variant_manifest() -> list[dict]:
    """Capability/runnability manifest; blocked reasons are part of result JSON."""
    out = []
    for name in ALL_VARIANTS:
        runnable = name in RUNNABLE
        out.append({
            "variant": name, "status": "RUNNABLE" if runnable else "BLOCKED",
            "runnable": runnable, "blocked_reason": None if runnable else BLOCKED_REASONS[name],
            "implementation": ({"zero_pad": "conv_halo=none (halo_scale=0)",
                                "window_mean": "conv_halo=mean (halo_scale=1)"}.get(name)
                               if runnable else None),
            "mse_gate_exempt": name.startswith("halo_"),
        })
    return out


# ---------------------------------------------------------------------------
# Pure numpy conv right pads + Step-1 depthwise MSE screen
# ---------------------------------------------------------------------------
def _where_out(where_out: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(np.asarray(where_out, dtype=np.float32))
    if u.ndim != 2 or u.shape[0] < 1 or u.shape[1] < 4:
        raise ValueError(f"where_out must be [C,E] with E>=4, got {u.shape}")
    if not np.isfinite(u).all():
        raise ValueError("where_out contains NaN or infinity")
    return u


def make_conv_right_pad(where_out: np.ndarray, variant: str) -> np.ndarray:
    """Return four right-pad frames ``[C,4]`` for the plan's numpy zoo."""
    u = _where_out(where_out)
    name = str(variant).strip().lower()
    c = u.shape[0]
    if name == "zero_pad":
        return np.zeros((c, 4), dtype=np.float32)
    mean = np.mean(u.astype(np.float64), axis=1).astype(np.float32)
    if name in ("window_mean", "halo_mask_tail4_l18_23", "halo_l0_5", "halo_l6_11", "halo_l0_11"):
        return np.ascontiguousarray(np.repeat(mean[:, None], 4, axis=1))
    if name == "reflect_pad":
        # Exact pre-registered order: u(E-1),u(E-2),u(E-3),u(E-4).
        return np.ascontiguousarray(u[:, -1:-5:-1])
    if name == "damped_repeat":
        last = u[:, -1].astype(np.float64)
        alpha = np.asarray(DAMPED_ALPHA, dtype=np.float64)[None, :]
        pad = alpha * last[:, None] + (1.0 - alpha) * mean.astype(np.float64)[:, None]
        return np.ascontiguousarray(pad.astype(np.float32))
    raise ValueError(f"unknown conv right pad {variant!r}; choose from {ALL_VARIANTS}")


def depthwise_tail_mse(where_out: np.ndarray, conv_state: np.ndarray, depthwise_weight: np.ndarray,
                       reference_tail: np.ndarray, variant: str) -> dict:
    """MSE on the last four real depthwise outputs for one right-pad variant."""
    u = _where_out(where_out)
    left = np.ascontiguousarray(np.asarray(conv_state, dtype=np.float32))
    c, e = u.shape
    if left.shape != (c, 4):
        raise ValueError(f"conv_state must be {(c, 4)}, got {left.shape}")
    w = np.asarray(depthwise_weight, dtype=np.float32)
    if w.ndim == 3 and w.shape[1:] == (1, 9):
        w = w[:, 0, :]
    if w.shape != (c, 9):
        raise ValueError(f"depthwise_weight must be {(c, 9)} or {(c, 1, 9)}, got {w.shape}")
    ref = np.asarray(reference_tail, dtype=np.float32)
    if ref.shape != (c, 4):
        raise ValueError(f"reference_tail must be {(c, 4)}, got {ref.shape}")
    if not (np.isfinite(left).all() and np.isfinite(w).all() and np.isfinite(ref).all()):
        raise ValueError("non-finite depthwise input")
    right = make_conv_right_pad(u, variant)
    extended = np.ascontiguousarray(np.concatenate([left, u, right], axis=1))  # C,E+8
    windows = np.lib.stride_tricks.sliding_window_view(extended, 9, axis=1)  # C,E,9
    conv = np.einsum("cek,ck->ce", windows.astype(np.float64), w.astype(np.float64))
    pred = conv[:, -4:]
    diff = pred - ref.astype(np.float64)
    return {
        "variant": str(variant), "mse": float(np.mean(diff * diff)),
        "sum_squared_error": float(np.sum(diff * diff)), "n_values": int(diff.size),
        "prediction_tail": pred.astype(np.float32), "right_pad": right,
    }


def _ratio(sse: float, zero_sse: float) -> float:
    if zero_sse == 0.0:
        return 1.0 if sse == 0.0 else math.inf
    return float(sse / zero_sse)


def screen_activation_npz(path: str | Path, *, variants: Sequence[str] = (
        "zero_pad", "window_mean", "reflect_pad", "damped_repeat")) -> dict:
    """Run the saved-activation numpy screen; no ORT and no model inference."""
    layer_results = []
    totals = {name: {"sse": 0.0, "n": 0} for name in variants}
    with np.load(Path(path), allow_pickle=False) as z:
        layers = sorted(int(k.rsplit("_", 1)[1]) for k in z.files
                        if k.startswith("where_out_") and k.rsplit("_", 1)[1].isdigit())
        if not layers:
            raise KeyError("NPZ has no where_out_<layer> arrays")
        for k in layers:
            required = (f"where_out_{k}", f"conv_state_{k}", f"depthwise_weight_{k}", f"reference_tail_{k}")
            missing = [name for name in required if name not in z]
            if missing:
                raise KeyError(f"layer {k} missing NPZ arrays: {missing}")
            per_variant = {}
            for name in variants:
                m = depthwise_tail_mse(z[f"where_out_{k}"], z[f"conv_state_{k}"],
                                       z[f"depthwise_weight_{k}"], z[f"reference_tail_{k}"], name)
                totals[name]["sse"] += m["sum_squared_error"]
                totals[name]["n"] += m["n_values"]
                per_variant[name] = {"mse": m["mse"], "sse": m["sum_squared_error"], "n": m["n_values"]}
            layer_results.append({"layer": int(k), "variants": per_variant})
    zero_mse = totals["zero_pad"]["sse"] / totals["zero_pad"]["n"] if totals["zero_pad"]["n"] else None
    summary = {}
    for name in variants:
        mse = totals[name]["sse"] / totals[name]["n"] if totals[name]["n"] else None
        ratio = _ratio(totals[name]["sse"], totals["zero_pad"]["sse"])
        summary[name] = {"mse": mse, "ratio_vs_zero": (ratio if math.isfinite(ratio) else None),
                         "ratio_vs_zero_is_infinite": not math.isfinite(ratio),
                         "passes_0_72_gate": bool(ratio <= MSE_GATE)}
    return {
        "npz": str(path), "layers": layers, "zero_pad_pooled_mse": zero_mse,
        "gate": {"max_ratio_vs_zero": MSE_GATE,
                 "exceptions": ["halo_mask_tail4_l18_23", "halo_l0_5", "halo_l6_11", "halo_l0_11"]},
        "variants": summary, "per_layer": layer_results,
        "note": "MSE eligibility does not remove the separate BLOCKED graph-transform requirements.",
    }


# ---------------------------------------------------------------------------
# Aggregation with U24 control, plan PASS and explicit kill/MSE fields
# ---------------------------------------------------------------------------
def _window_comparisons(rows: Sequence[dict], names: Sequence[str]) -> dict:
    aggs = {name: e2a._variant_aggregate(rows, name) for name in names}
    canary_rows = [r for r in rows if r.get("dataset") == "canaries"]
    canary_aggs = ({name: e2a._variant_aggregate(canary_rows, name) for name in names}
                   if canary_rows else None)
    control = aggs["window_mean"]
    out = {}
    for name in names:
        if name == "window_mean":
            continue
        a = aggs[name]
        w6c, w6v = control["mutable_wer_by_h"]["6"], a["mutable_wer_by_h"]["6"]
        improvement = (w6c - w6v) if w6c is not None and w6v is not None else None
        drift = (-improvement) if improvement is not None else None
        c_blank = control["collapse_blank_metrics"]["speech_active_blank_probe_ticks"]
        v_blank = a["collapse_blank_metrics"]["speech_active_blank_probe_ticks"]
        eliminates = bool(c_blank > 0 and v_blank == 0)
        new_collapses = a["collapse_blank_metrics"]["probe_collapse_count"] - control["collapse_blank_metrics"]["probe_collapse_count"]
        new_loops = a["collapse_blank_metrics"]["loop_4gram_h6_count"] - control["collapse_blank_metrics"]["loop_4gram_h6_count"]
        if canary_aggs is None:
            new_canary_collapses = new_canary_loops = None
        else:
            new_canary_collapses = (canary_aggs[name]["collapse_blank_metrics"]["probe_collapse_count"] -
                                    canary_aggs["window_mean"]["collapse_blank_metrics"]["probe_collapse_count"])
            new_canary_loops = (canary_aggs[name]["collapse_blank_metrics"]["loop_4gram_h6_count"] -
                                canary_aggs["window_mean"]["collapse_blank_metrics"]["loop_4gram_h6_count"])
        canary_kill = bool((new_canary_collapses is not None and new_canary_collapses > 0) or
                           (new_canary_loops is not None and new_canary_loops > 0))
        out[name] = {
            "wer_h6_improvement_pp_vs_window_mean": improvement,
            "wer_h6_regression_pp_vs_window_mean": drift,
            "eliminates_speech_active_probe_blankouts": eliminates,
            "blankout_ticks_window_mean": int(c_blank), "blankout_ticks_variant": int(v_blank),
            "new_probe_collapses": int(new_collapses), "new_loops_h6": int(new_loops),
            "new_canary_collapses": new_canary_collapses, "new_canary_loops_h6": new_canary_loops,
            "pass_criteria": {
                "wer_h6_improvement_ge_0_4pp": bool(improvement is not None and improvement >= 0.4),
                "or_eliminates_blankouts_with_wer_drift_le_0_1pp": bool(eliminates and drift is not None and drift <= 0.1),
            },
            "kill_criteria": {
                "new_canary_collapse_or_loop": canary_kill,
                "mse_ratio_above_0_72": None,  # filled when an optional saved-activation screen is supplied
                "note": "Exp 2B pre-registers the 0.72 MSE screen and PASS rule, but no separate numeric WER-kill threshold.",
            },
        }
        out[name]["pass"] = bool((out[name]["pass_criteria"]["wer_h6_improvement_ge_0_4pp"] or
                                  out[name]["pass_criteria"]["or_eliminates_blankouts_with_wer_drift_le_0_1pp"])
                                 and new_collapses <= 0 and new_loops <= 0 and not canary_kill)
    return out


def aggregate_results(rows: Sequence[dict], args, runtime: dict, names: Sequence[str], *,
                      lock_wait_s: float = 0.0, mse_screen: Optional[dict] = None) -> dict:
    aggs = {name: e2a._variant_aggregate(rows, name) for name in names}
    control = aggs["window_mean"]
    comparisons = _window_comparisons(rows, names)
    if mse_screen is not None:
        for name, cmp in comparisons.items():
            if name in mse_screen.get("variants", {}):
                entry = mse_screen["variants"][name]
                ratio = entry["ratio_vs_zero"]
                cmp["kill_criteria"]["mse_ratio_above_0_72"] = bool(not entry["passes_0_72_gate"])
                cmp["mse_ratio_vs_zero"] = ratio
                cmp["mse_ratio_vs_zero_is_infinite"] = bool(entry["ratio_vs_zero_is_infinite"])
    parity = [p for r in rows for p in r.get("parity_vs_u24", {}).values()]
    parity_exact = all(bool(p.get("exact")) for p in parity) if parity else None
    res = mtkv.new_result_schema(
        experiment_id=EXPERIMENT_ID, track="A",
        config={"q_tick": e2a.Q_TICK, "q_commit": e2a.Q_COMMIT, "a_commit": e2a.A_COMMIT,
                "a_min": e2a.A_MIN, "L": 128, "W": 128, "normalizer": f"running_two_view_{args.preview_mode}",
                "boundary_fix": "conv_right_pad_zoo", "rescue": "off", "final_pass": "off",
                "variants": list(names), "u24_control": {"Q": 16, "A": 24, "halo": "zero"},
                "graph_opts": list(se.DEFAULT_GRAPH_OPTS) + ["conv_halo"], "horizons": list(e2a.HORIZONS),
                "whole_hidden_diagnostic_utts": int(args.whole_hidden)},
        dataset={"name": str(args.datasets), "n_utts": len(rows),
                 "audio_s": round(sum(float(r.get("dur_s", 0.0)) for r in rows), 2), "scorer": "whisper_proxy"},
        runtime=runtime,
        notes="Only zero_pad/window_mean are runnable without new ONNX surgery; all other zoo entries remain explicitly BLOCKED.")
    res["runtime"]["contention_flag"] = bool(lock_wait_s > 1.0)
    res["accuracy"].update({
        "spine_pure_wer": control["spine_pure_wer"], "spine_effective_wer": control["spine_pure_wer"],
        "mutable_wer_by_h": control["mutable_wer_by_h"],
        "token_survival_by_h": control["token_survival_by_h"],
        "flicker_edits_per_100w": control["flicker_edits_per_100w_by_h"]["6"],
        "empty_count": control["collapse_blank_metrics"]["empty_replay_h6_count"],
        "loop_4gram_count": control["collapse_blank_metrics"]["loop_4gram_h6_count"],
        "commit_exact_vs_u24": parity_exact,
    })
    res["latency_s"]["tick_s"] = e2a.Q_TICK * se.FRAME_S
    res["compute"].update({
        "e2e_rtf": control["compute"]["e2e_rtf"], "enc_rtf": control["compute"]["enc_rtf"],
        "dec_rtf": control["compute"]["dec_rtf"],
        "chunk_ms_mean": control["compute"]["chunk_ms"]["mean"],
        "chunk_ms_p50": control["compute"]["chunk_ms"]["p50"],
        "chunk_ms_p95": control["compute"]["chunk_ms"]["p95"],
        "chunk_ms_max": control["compute"]["chunk_ms"]["max"],
    })
    full_default = (not args.keys and not args.limit and set(args.datasets.split(",")) >= set(e2a.DEFAULT_DATASETS))
    # Blocked zoo members prevent a whole-experiment PASS claim even if a control pair passes.
    selected_blocked = [v for v in args._selected_manifest if not v["runnable"] and v["requested"]]
    any_pass = any(c.get("pass") for c in comparisons.values())
    verdict = "PASS" if full_default and any_pass and not selected_blocked and parity_exact is True else "DIAGNOSTIC"
    res["gate_verdict"] = verdict
    res["diagnostics"] = {
        "window_mean_control": "window_mean",
        "u24_a24_control": {"Q": 16, "A": 24, "halo": "zero",
                            "spine_wer": e2a._pool_spine_wer([r["u24_a24_control"] for r in rows]) if rows else None},
        "variants": aggs, "paired_comparisons_vs_window_mean": comparisons,
        "capability_manifest": args._selected_manifest,
        "blocked_variants": [v["variant"] for v in args._selected_manifest if not v["runnable"]],
        "blocked_reasons": {v["variant"]: v["blocked_reason"] for v in args._selected_manifest if not v["runnable"]},
        "mse_screen": mse_screen,
        "parity_vs_u24": {"exact": parity_exact, "n_comparisons": len(parity),
                          "maxabs_commit_frames": max((float(p.get("maxabs_commit_frames", 0.0)) for p in parity), default=None)},
        "full_preregistered_dataset_gate": bool(full_default), "lock_wait_s": round(float(lock_wait_s), 3),
        "latest_coverage_replay": "Same explicit real-frame latest-coverage replay as Exp 2A; no spine repair of covered blank frames.",
        "token_survival_definition": "Mutable probe tokens only (LCS versus final spine); uncovered spine replay tokens are excluded.",
    }
    return res


# ---------------------------------------------------------------------------
# CLI / lock-guarded runtime
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 2B conv-right-pad zoo + layer/hybrid capability manifest")
    ap.add_argument("--datasets", default=",".join(e2a.DEFAULT_DATASETS))
    ap.add_argument("--keys", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--variants", default="all", help=f"all or comma subset of {','.join(ALL_VARIANTS)}")
    ap.add_argument("--preview-mode", choices=("auto", "frozen", "blend"), default="auto")
    ap.add_argument("--whole-hidden", type=int, default=10, metavar="N",
                    help="probe-vs-whole hidden cosine/rel-L2 on first N work items (0=off; default 10)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--mse-npz", default=None, help="optional saved-activation NPZ for pure Step-1 MSE screen")
    ap.add_argument("--preflight-only", action="store_true", help="run numpy MSE screen only; no ORT, datasets or lock")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--lock-max-wait", type=float, default=None)
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def _select(arg: str) -> tuple[list[str], list[dict]]:
    if str(arg).strip().lower() == "all":
        requested = list(ALL_VARIANTS)
    else:
        requested = [x.strip() for x in str(arg).split(",") if x.strip()]
    bad = [x for x in requested if x not in ALL_VARIANTS]
    if bad:
        raise ValueError(f"unknown Exp 2B variants {bad}; choose from {ALL_VARIANTS}")
    if "window_mean" not in requested:
        requested.insert(0, "window_mean")
    manifest = variant_manifest()
    requested_set = set(requested)
    for v in manifest:
        v["requested"] = v["variant"] in requested_set
    runnable = [x for x in requested if x in RUNNABLE]
    return runnable, manifest


def _write_json(path: Optional[str], result: dict) -> None:
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=mtkv._json_default), encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        names, manifest = _select(args.variants)
        args._selected_manifest = manifest
        if int(args.whole_hidden) < 0:
            raise ValueError("--whole-hidden must be >= 0")
        mse_screen = screen_activation_npz(args.mse_npz) if args.mse_npz else None
    except Exception as exc:  # noqa: BLE001
        print(f"[exp2b] config/MSE error: {exc}", file=sys.stderr)
        return 2
    if args.preflight_only:
        if mse_screen is None:
            print("[exp2b] --preflight-only requires --mse-npz", file=sys.stderr)
            return 2
        result = mtkv.new_result_schema(experiment_id=EXPERIMENT_ID + "_numpy_preflight", track="A",
                                        dataset={"name": "saved_where_out_npz", "n_utts": 0, "audio_s": 0.0},
                                        notes="Pure numpy depthwise MSE screen; no ORT inference or WER.")
        result["gate_verdict"] = "DIAGNOSTIC"
        result["diagnostics"] = {"mse_screen": mse_screen, "capability_manifest": manifest}
        _write_json(args.out_json, result)
        print(json.dumps(result if args.out_json is None else {"wrote": args.out_json, "variants": mse_screen["variants"]},
                         indent=1, default=mtkv._json_default))
        return 0
    if args.check_env:
        print(json.dumps({"experiment_id": EXPERIMENT_ID, "runnable_selected": names,
                          "capability_manifest": manifest, "heavy_lock": str(mtkv.HEAVY_LOCK),
                          "heavy_lock_busy": mtkv.HEAVY_LOCK.exists(), "whole_hidden_diagnostic_utts": args.whole_hidden,
                          "mse_screen_supplied": mse_screen is not None}, indent=1))
        return 0
    if not hasattr(se.RunningNormalizer, "preview_normalize"):
        print("[exp2b] BLOCKED: RunningNormalizer.preview_normalize is required", file=sys.stderr)
        return 2
    try:
        work = e2a._load_work(args)
    except Exception as exc:  # noqa: BLE001
        print(f"[exp2b] dataset error: {exc}", file=sys.stderr)
        return 1
    print(f"[exp2b] n={len(work)} runnable={names} "
          f"blocked={[v['variant'] for v in manifest if v['requested'] and not v['runnable']]}", flush=True)
    if args.dry_run:
        for ds, item in work:
            raw = e2a._raw_mel(item["raw_mel"])
            print(f"  {ds}:{item['key']} raw_mel={raw.shape} A_min=6 zero_pad+window_mean "
                  f"U24_A24_control=yes MSE_npz={args.mse_npz is not None} whole_hidden={args.whole_hidden > 0}")
        return 0

    ckpt = None
    done: dict[str, dict] = {}
    if args.ckpt_dir:
        sig = {"experiment_id": EXPERIMENT_ID, "datasets": args.datasets,
               "keys": [f"{ds}:{it['key']}" for ds, it in work], "threads": int(args.threads),
               "runnable_variants": names, "requested_variants": args.variants,
               "preview_mode": args.preview_mode, "u24_control": True, "whole_hidden": int(args.whole_hidden),
               "mse_npz": str(args.mse_npz) if args.mse_npz else None}
        ckpt = mtkv.Checkpoint(Path(args.ckpt_dir), sig)
        done = ckpt.load_rows()
        if done:
            print(f"[exp2b] resuming {len(done)} rows", flush=True)
    runtime = {"threads": int(args.threads), "ort_version": mtkv._ort_version(), "cpu": mtkv._cpu_name()}
    wn = e1a.get_whisper_normalizer()
    lock_wait_s = 0.0
    rows_this_run = 0
    whole_hidden_s_total = 0.0
    try:
        with mtkv.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s = lock.wait_s
            cache_dir = Path(args.cache_dir) if args.cache_dir else (e2a.TMP / "wave12" / "rewind_onnx_cache")
            enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
            graph_opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
            t0 = time.perf_counter()
            session = se.build_encoder_session(enc_path, lookahead_q=e2a.Q_COMMIT, threads=int(args.threads),
                                               cache_dir=cache_dir, verbose=True, check=True, graph_opts=graph_opts)
            enc = mtkv.MTKVEncoder(session, core_q=e2a.Q_COMMIT, lookahead=e2a.A_COMMIT,
                                   left_cache=128, cache_window=128, mask_mode="chunk_full",
                                   hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
            tdt = se.TDTDecoder(args.model_dir, threads=int(args.threads))
            runtime["cold_start_s"] = round(time.perf_counter() - t0, 2)
            engines = {
                name: e2a.TailPadEngine(enc, tdt, q_tick=e2a.Q_TICK, q_commit=e2a.Q_COMMIT,
                                        a_commit=e2a.A_COMMIT, a_min=e2a.A_MIN,
                                        preview_mode=args.preview_mode, keep_commit_frames=True,
                                        pad_kind="none", pad_frames=0,
                                        halo_mode=("none" if name == "zero_pad" else "mean"))
                for name in names
            }
            for idx, (ds, item) in enumerate(work):
                unique_key = f"{ds}:{item['key']}"
                if unique_key in done:
                    continue
                raw = e2a._raw_mel(item["raw_mel"])
                ref = str(item.get("ref") or "")
                whole = None
                if idx < int(args.whole_hidden):
                    whole_t0 = time.perf_counter()
                    whole = e2a.whole_hidden_running(session, raw)
                    whole_hidden_s_total += time.perf_counter() - whole_t0
                runs_live = {}
                for name in names:
                    engines[name].whole_frames = whole
                    row = engines[name].run_utterance(raw, key=str(item["key"]), ref=ref,
                                                      dur_s=float(item.get("dur_s") or raw.shape[1] / 100.0))
                    runs_live[name] = e2a.finalize_run(row, wn=wn)
                u24 = mtkv.run_u24_baseline(session, tdt, raw, core_q=16, lookahead=24, keep_frames=True)
                u24["committed_wer"] = e1a.wer_counts(ref, u24["committed_text"], wn)
                parity = {name: mtkv.compare_parity(runs_live[name], u24, atol=0.0) for name in names}
                runs = {name: e2a.json_safe_run(row) for name, row in runs_live.items()}
                u24_safe = {k: v for k, v in u24.items() if k != "chunks"}
                u24_safe["chunks"] = [{k: v for k, v in ch.items() if k != "frames"} for ch in u24["chunks"]]
                out_row = {"key": unique_key, "utterance_key": str(item["key"]), "dataset": ds, "ref": ref,
                           "dur_s": float(item.get("dur_s") or raw.shape[1] / 100.0),
                           "runs": runs, "u24_a24_control": u24_safe, "parity_vs_u24": parity}
                if ckpt is not None:
                    ckpt.append(out_row)
                done[unique_key] = out_row
                rows_this_run += 1
                parity_text = ", ".join(f"{n}:{p['exact']}" for n, p in parity.items())
                print(f"[exp2b] {idx + 1}/{len(work)} {unique_key}: "
                      f"parity={{{parity_text}}} "
                      f"window_wer6={runs['window_mean']['probe_replay_by_h']['6']['wer']['wer']}", flush=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    result = aggregate_results(list(done.values()), args, runtime, names,
                               lock_wait_s=lock_wait_s, mse_screen=mse_screen)
    result["diagnostics"]["run_rows"] = rows_this_run
    result["diagnostics"]["resumed_rows"] = len(done) - rows_this_run
    result["diagnostics"]["whole_hidden_extra_encoder_s"] = round(whole_hidden_s_total, 4)
    result["diagnostics"]["whole_hidden_compute_note"] = "Excluded from streaming RTF; reported separately as diagnostic whole-file encoder work."
    if args.ckpt_dir:
        result["ckpt_dir"] = str(args.ckpt_dir)
    _write_json(args.out_json, result)
    if args.out_json:
        print(f"[exp2b] wrote {args.out_json} verdict={result['gate_verdict']}", flush=True)
    else:
        print(json.dumps({k: result[k] for k in ("experiment_id", "accuracy", "gate_verdict", "diagnostics")},
                         indent=1, default=mtkv._json_default), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
