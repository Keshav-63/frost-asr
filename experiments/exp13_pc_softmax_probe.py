#!/usr/bin/env python3
"""Exp 1.3 / M2-S3: PC-Softmax and Mean-Field ``v_bg`` micro-eval.

The reference implementation in this file is deliberately Python/NumPy-only.  It
adds one virtual *background* mass to the softmax denominator; it never appends a
key/value to the exported KV cache and never edits production ONNX.

For finite active logits ``s_i`` and ``m = max(0, T_ref - W_act)``:

* discard the top 15% of active logits for the background estimate;
* ``mu_bg = mean(s_trim)`` and ``sigma_bg = min(3, 1.25 * std(s_trim))``;
* ``b_pc = log(m) + mu_bg + 0.5 * sigma_bg**2``;
* use ``z_bg = exp(b_pc - s_max)`` in the stable softmax denominator.

The ``v0`` arm has no background numerator.  The ``mean_field`` arm adds
``z_bg * v_bg_mean`` to the numerator, with ``v_bg_mean`` defaulting to the mean
of the active value vectors.  ``m=0`` is an exact no-op.

ORT driver contract
-------------------
Stock ONNX Runtime has no Python pre-softmax callback.  Consequently the real
entry point accepts an explicit ``--ort-adapter module:factory`` rather than
silently performing graph surgery.  The factory returns a callable with this
contract::

    measurement = executor(target=..., variant=..., hook=...)

``hook`` is a :class:`PCSoftmaxHook`; the adapter applies it to missing *future*
keys while replaying the requested target.  The executor is called inside
``HeavyLock`` and returns pooled count fields documented in
:func:`run_ort_driver`.  This keeps the later ORT integration explicit, testable,
and unable to claim a measurement when no Python-hook adapter exists.

PASS requires zero U24 regressions and either a >=2.0 pp Libri90 MT-KV h=6 WER
cut or rescue of >=50% of the Exp 2E Q8/A6 baseline collapses.  KILL is a
measured h=6 cut <1.5 pp when neither PASS route succeeds.  Missing evidence is
DIAGNOSTIC, never PASS/KILL.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import mtkv_proto as mtkv  # noqa: E402  (no ORT import)

TRIM_FRACTION = 0.15
SIGMA_SCALE = 1.25
SIGMA_CAP = 3.0
REFERENCE_FUTURE = 24
ACTIVE_FUTURE = 6
TARGETS = ("q8a6", "mtkv_h6")
VARIANTS = ("v0", "mean_field")
H6_PASS_CUT_PP = 2.0
H6_KILL_CUT_PP = 1.5
COLLAPSE_RESCUE_PASS_FRACTION = 0.5


def _active_logits(logits) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 1 or x.size < 1:
        raise ValueError(f"active logits must be a nonempty rank-1 vector, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("active logits must be finite; remove masked/inactive keys before the PC hook")
    return x


def background_stats(logits, T_ref: int, W_act: Optional[int] = None) -> dict:
    """Return the PC background statistics and stabilized denominator weight.

    Top-trimming uses ``floor(0.15 * W_act)`` elements, so 20 logits remove
    exactly three and a single logit remains well-defined.  The denominator is
    not computed here; :func:`pc_attention` adds the returned ``weight`` exactly
    once.  For ``m=0``, ``b_pc`` is null (rather than ``log(0)``) and weight is 0.
    """
    x = _active_logits(logits)
    w_act = int(x.size if W_act is None else W_act)
    t_ref = int(T_ref)
    if w_act != x.size:
        raise ValueError(f"W_act={w_act} does not match active logits length {x.size}")
    if w_act < 1 or t_ref < 0:
        raise ValueError("W_act must be >=1 and T_ref must be >=0")
    m = max(0, t_ref - w_act)
    ordered = np.sort(x)
    n_trim = int(math.floor(TRIM_FRACTION * x.size))
    trimmed = ordered[: x.size - n_trim]
    if trimmed.size < 1:  # defensive; floor(0.15*n) always leaves at least one
        raise AssertionError("top trimming removed every active logit")
    mu = float(np.mean(trimmed, dtype=np.float64))
    sigma = min(SIGMA_CAP, SIGMA_SCALE * float(np.std(trimmed, ddof=0)))
    s_max = float(np.max(x))
    b_pc = (math.log(m) + mu + 0.5 * sigma * sigma) if m else None
    weight = math.exp(float(b_pc) - s_max) if m else 0.0
    return {
        "m": int(m), "W_act": int(w_act), "T_ref": int(t_ref),
        "n_trimmed_top": int(n_trim), "trimmed_logits": trimmed,
        "mu_bg": mu, "sigma_bg": float(sigma), "s_max": s_max,
        "b_pc": b_pc, "weight": float(weight),
    }


def pc_attention(
    logits,
    values,
    T_ref: int,
    W_act: Optional[int] = None,
    *,
    mean_field: bool = False,
    v_bg_mean=None,
) -> dict:
    """Apply PC-Softmax to one active query row and optional value matrix.

    ``values`` has shape ``[W_act, ...]``.  The returned active probabilities
    sum to ``1-background_probability`` rather than one.  With ``mean_field=0``
    the context is the zero-background-numerator arm; with ``mean_field=1`` the
    numerator includes ``weight * v_bg_mean``.
    """
    x = _active_logits(logits)
    stats = background_stats(x, T_ref, W_act)
    v = np.asarray(values, dtype=np.float64)
    if v.ndim < 1 or v.shape[0] != x.size:
        raise ValueError(f"values first dimension must be W_act={x.size}, got {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError("active values must be finite")
    if v_bg_mean is None:
        bg_value = np.mean(v, axis=0, dtype=np.float64)
    else:
        bg_value = np.asarray(v_bg_mean, dtype=np.float64)
        if bg_value.shape != v.shape[1:]:
            raise ValueError(f"v_bg_mean shape {bg_value.shape} != value trailing shape {v.shape[1:]}")
        if not np.isfinite(bg_value).all():
            raise ValueError("v_bg_mean must be finite")
    exp_active = np.exp(x - stats["s_max"])
    active_sum = float(np.sum(exp_active, dtype=np.float64))
    denominator = active_sum + stats["weight"]
    probabilities = exp_active / denominator
    background_probability = stats["weight"] / denominator
    numerator = np.tensordot(exp_active, v, axes=(0, 0))
    if mean_field and stats["m"]:
        numerator = numerator + stats["weight"] * bg_value
    context = numerator / denominator
    # Independent plain-softmax reference, also used by tests to prove m=0 no-op.
    plain = exp_active / active_sum
    return {
        **stats,
        "exp_active": exp_active,
        "active_exp_sum": active_sum,
        "denominator": float(denominator),
        "probabilities": probabilities,
        "plain_probabilities": plain,
        "background_probability": float(background_probability),
        "context": context,
        "v_bg_mean": bg_value,
        "mean_field": bool(mean_field),
    }


def future_pc_attention(
    logits,
    values,
    *,
    active_future: int = ACTIVE_FUTURE,
    reference_future: int = REFERENCE_FUTURE,
    mean_field: bool = False,
    v_bg_mean=None,
) -> dict:
    """Apply the hook only to missing future keys (Q8/A6 and MT-KV h=6).

    Both planned targets compare six active future frames with the U24 A=24
    reference, hence ``m=18`` per active query row.  The function encodes this as
    ``T_ref = W_act + max(0, reference_future-active_future)``; left-context
    keys are not counted as missing.
    """
    active = int(active_future)
    reference = int(reference_future)
    if active < 0 or reference < 0:
        raise ValueError("active_future/reference_future must be >=0")
    missing_future = max(0, reference - active)
    out = pc_attention(
        logits, values, int(np.asarray(logits).size) + missing_future,
        mean_field=mean_field, v_bg_mean=v_bg_mean,
    )
    out.update({
        "active_future": active, "reference_future": reference,
        "missing_future": int(missing_future),
        "scope": "missing_future_keys_only",
    })
    return out


class PCSoftmaxHook:
    """Picklable callable supplied to a later Python-hook ORT adapter."""

    def __init__(self, variant: str, *, active_future: int = ACTIVE_FUTURE,
                 reference_future: int = REFERENCE_FUTURE):
        if variant not in VARIANTS:
            raise ValueError(f"unknown PC variant {variant!r}; choose from {VARIANTS}")
        self.variant = str(variant)
        self.active_future = int(active_future)
        self.reference_future = int(reference_future)

    @property
    def mean_field(self) -> bool:
        return self.variant == "mean_field"

    def __call__(self, logits, values, **kwargs) -> dict:
        active = int(kwargs.pop("active_future", self.active_future))
        reference = int(kwargs.pop("reference_future", self.reference_future))
        v_bg_mean = kwargs.pop("v_bg_mean", None)
        if kwargs:
            raise TypeError(f"unexpected PC hook arguments: {sorted(kwargs)}")
        return future_pc_attention(
            logits, values, active_future=active, reference_future=reference,
            mean_field=self.mean_field, v_bg_mean=v_bg_mean,
        )


def evaluate_pc_gate(summary: dict) -> dict:
    """Evaluate PASS/KILL from complete measured counts; no evidence invention."""
    def optional_float(name):
        value = summary.get(name)
        return None if value is None else float(value)

    h6_base = optional_float("h6_baseline_wer")
    h6_variant = optional_float("h6_variant_wer")
    cut = (h6_base - h6_variant) if h6_base is not None and h6_variant is not None else None
    baseline_collapses = summary.get("q8a6_baseline_collapses")
    rescued = summary.get("q8a6_rescued")
    regressions = summary.get("u24_regressions")
    collapse_complete = baseline_collapses is not None and rescued is not None
    n_collapse = int(baseline_collapses or 0)
    n_rescued = int(rescued or 0)
    n_regressions = int(regressions or 0)
    rescue_fraction = (n_rescued / n_collapse) if collapse_complete and n_collapse else None
    zero_regressions = regressions is not None and n_regressions == 0
    h6_pass = bool(cut is not None and cut >= H6_PASS_CUT_PP)
    rescue_pass = bool(
        collapse_complete and n_collapse > 0 and
        rescue_fraction is not None and rescue_fraction >= COLLAPSE_RESCUE_PASS_FRACTION
    )
    pass_criteria = {
        "zero_u24_regressions": zero_regressions,
        "h6_wer_cut_ge_2pp": h6_pass,
        "q8a6_collapse_rescue_ge_50pct": rescue_pass,
    }
    kill_cut = bool(cut is not None and cut < H6_KILL_CUT_PP)
    if regressions is not None and n_regressions > 0:
        verdict = "FAIL"
    elif zero_regressions and (h6_pass or rescue_pass):
        verdict = "PASS"
    elif kill_cut:
        verdict = "KILL"
    elif cut is None and not collapse_complete:
        verdict = "DIAGNOSTIC"
    else:
        verdict = "FAIL"
    return {
        "gate_verdict": verdict,
        "h6_wer_cut_pp": cut,
        "q8a6_rescue_fraction": rescue_fraction,
        "pass_criteria": pass_criteria,
        "kill_criteria": {"h6_wer_cut_lt_1_5pp": kill_cut},
        "thresholds": {
            "h6_pass_cut_pp": H6_PASS_CUT_PP, "h6_kill_cut_pp": H6_KILL_CUT_PP,
            "collapse_rescue_pass_fraction": COLLAPSE_RESCUE_PASS_FRACTION,
            "u24_regressions_allowed": 0,
        },
    }


def _empty_counts() -> dict:
    return {
        "h6_baseline_edits": 0, "h6_baseline_words": 0,
        "h6_variant_edits": 0, "h6_variant_words": 0,
        "q8a6_baseline_collapses": 0, "q8a6_rescued": 0,
        "q8a6_rows": 0, "u24_regressions": 0,
    }


def _merge_counts(destination: dict, measurement: dict, target: str) -> None:
    if target not in TARGETS:
        raise ValueError(f"adapter returned unknown target {target!r}")
    for key in destination:
        value = measurement.get(key, 0)
        if value is None:
            value = 0
        ivalue = int(value)
        if ivalue < 0 or ivalue != float(value):
            raise ValueError(f"measurement {key} must be a nonnegative integer, got {value!r}")
        destination[key] += ivalue


def _counts_to_summary(counts: dict) -> dict:
    if counts["h6_baseline_words"] != counts["h6_variant_words"]:
        raise ValueError("paired h=6 baseline/variant reference word counts differ")
    words = counts["h6_baseline_words"]
    return {
        **counts,
        "h6_baseline_wer": (100.0 * counts["h6_baseline_edits"] / words) if words else None,
        "h6_variant_wer": (100.0 * counts["h6_variant_edits"] / words) if words else None,
        "q8a6_baseline_collapses": (counts["q8a6_baseline_collapses"] if counts["q8a6_rows"] else None),
        "q8a6_rescued": counts["q8a6_rescued"] if counts["q8a6_rows"] else None,
    }


def run_ort_driver(
    executor: Callable,
    *,
    targets: Sequence[str] = TARGETS,
    variants: Sequence[str] = VARIANTS,
    lock_factory=mtkv.HeavyLock,
    lock_max_wait: Optional[float] = None,
) -> dict:
    """Run a supplied Python-hook ORT adapter under HeavyLock and apply gates.

    The executor must return nonnegative integer count fields from
    :func:`_empty_counts`.  ``h6_*`` fields are required on ``mtkv_h6``;
    ``q8a6_*`` fields are required on ``q8a6``.  ``q8a6_rows`` is the number of
    evaluated Q8/A6 utterances (12 for the planned collapse gate).  U24
    regressions are pooled across targets.  No WER percentages are macro-
    averaged: h=6 WER is computed from pooled edits/reference words.
    """
    targets = tuple(targets)
    variants = tuple(variants)
    if not targets or any(t not in TARGETS for t in targets):
        raise ValueError(f"targets must be a nonempty subset of {TARGETS}")
    if not variants or any(v not in VARIANTS for v in variants):
        raise ValueError(f"variants must be a nonempty subset of {VARIANTS}")
    measurements = []
    with lock_factory(verbose=True, max_wait_s=lock_max_wait) as lock:
        for variant in variants:
            hook = PCSoftmaxHook(variant)
            for target in targets:
                row = executor(target=target, variant=variant, hook=hook)
                if not isinstance(row, dict):
                    raise TypeError("ORT adapter must return a measurement dictionary")
                measurements.append({"target": target, "variant": variant, "counts": dict(row)})
        lock_wait_s = float(getattr(lock, "wait_s", 0.0))
    results = {}
    for variant in variants:
        counts = _empty_counts()
        for row in measurements:
            if row["variant"] == variant:
                _merge_counts(counts, row["counts"], row["target"])
        summary = _counts_to_summary(counts)
        results[variant] = {**summary, **evaluate_pc_gate(summary)}
    return {
        "experiment_id": "wave16_exp13_pc_softmax_probe", "track": "M2-S3",
        "measurement_label": "MEASURED", "python_hook_only": True,
        "production_onnx_modified": False, "targets": list(targets),
        "variants": results, "measurements": measurements,
        "runtime": {"lock_wait_s": lock_wait_s, "contention_flag": bool(lock_wait_s > 1.0)},
        "gate_scope": "Libri90 h=6 + Exp2E Q8/A6 collapses + U24 regression guard",
    }


def _load_adapter(spec: str) -> Callable:
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("--ort-adapter must have the form module:callable_factory")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    executor = factory()
    if not callable(executor):
        raise TypeError(f"ORT adapter factory {spec!r} did not return a callable")
    return executor


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ort-adapter", required=True,
                    help="Python-hook adapter factory, module:callable; called only inside HeavyLock")
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out-json", default="results/wave16_exp13_pc_softmax.json")
    ap.add_argument("--lock-max-wait", type=float, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        targets = tuple(x.strip() for x in args.targets.split(",") if x.strip())
        variants = tuple(x.strip() for x in args.variants.split(",") if x.strip())
        executor = _load_adapter(args.ort_adapter)
        result = run_ort_driver(
            executor, targets=targets, variants=variants, lock_max_wait=args.lock_max_wait)
        out = Path(args.out_json)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
        print(json.dumps({"variants": {k: v["gate_verdict"] for k, v in result["variants"].items()},
                          "out_json": str(out)}, indent=1))
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"[exp13-pc] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
