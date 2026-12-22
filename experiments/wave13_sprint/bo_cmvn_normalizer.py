"""BO-CMVN: bimodal occupancy-anchored streaming CMVN for Frost-ASR (temp, wave-13 screen).

Drop-in ``RunningNormalizer`` subclass (Python only; no ONNX/graph changes, zero added
latency, identical block schedule 128/192/256/320 then +128, identical frame count and
emit timing).  Each 128-mel block (or partial flush block) is processed causally:

1. Per-frame speech/silence gate from the production raw-mel activity score
   ``score = raw.max(axis=0)`` and threshold ``GATE_RAW_MEL_MAX = -12.0``:
   * ``mode="hard"``: ``w_S = 1[score > gate]``, ``w_N = 1 - w_S``.
   * ``mode="soft"``: ``w_S = sigmoid((score - gate) / soft_temp)`` (clipped exponent),
     ``w_N = 1 - w_S`` -- soft posterior occupancy intended to avoid hard-gate
     brittleness on room noise / weak speech.
   Optionally (``lead_rule="exclude_pre_onset"``) frames before the first active frame
   of the utterance (leading all-silent blocks and the pre-onset part of the onset
   block) update only the silence component and are excluded from the occupancy
   counts (the silence component still trains on them, and every frame is still
   normalized by the reconstructed total statistics).
2. Per-feature speech (S) and silence (N) components carry weighted Welford statistics
   ``(n_c, mu_c, M2_c)`` seeded with Bayesian pseudo-count priors ``kappa_c`` at
   calibration speech / silence component statistics (held-out LibriSpeech test-clean
   clips disjoint from the eval slices; closed-form calibration module, no weights).
3. Occupancy counts ``occ_S, occ_N`` start from Bayesian pseudo-counts
   ``occ_a_speech, occ_a_silence`` (prior speech occupancy ``a_S/(a_S+a_N)``) and
   accumulate the frame occupancy weights.
4. Reconstruct total per-feature statistics by the law of total variance::

       pi_S = occ_S / (occ_S + occ_N);  pi_N = 1 - pi_S
       mu   = pi_S * mu_S + pi_N * mu_N
       var  = pi_S * var_S + pi_N * var_N + pi_S * pi_N * (mu_S - mu_N)^2

   and normalize **every** frame in the block with these total statistics
   ``(x - mu) / (sqrt(max(var, 0)) + eps)``.  Components are never used to normalize
   frames separately, so silence is not normalized with speech-only statistics.

Guards: if a component has no observed frames yet its posterior equals its calibration
prior (via ``kappa_c > 0``); if both occupancy counts were zero the prior occupancy is
used; variances are clamped >= 0 and the denominator keeps the production ``+ eps``.
With exact hard occupancy, zero priors and no leading exclusion, the law of total
variance reconstruction is algebraically identical to stock cumulative Welford
(verified in ``bo_cmvn_screen.py --self-test``); gains therefore come only from the
component-specific priors/shrinkage, soft occupancy, or leading-silence exclusion.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from frost.stream.stateful_encoder import GATE_RAW_MEL_MAX, N_MELS, RunningNormalizer
except ImportError:  # convenience when run from the temp dir
    _REPO = Path(os.environ.get("FROST_REPO", r"C:\Users\Keshav suthar\Desktop\frost-asr"))
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from frost.stream.stateful_encoder import GATE_RAW_MEL_MAX, N_MELS, RunningNormalizer

__all__ = ["BicomponentNormalizer", "load_calibration_priors", "VARIANT_CONFIGS", "build_bocmvn"]

_WORK = Path(__file__).resolve().parent
_WEIGHT_EPS = 1e-9


def load_calibration_priors(path=None) -> dict:
    """Load the BO-CMVN component priors (``bo_cmvn_priors.npz`` + meta JSON)."""
    cands = [Path(path)] if path is not None else [_WORK / "bo_cmvn_priors.npz"]
    for p in cands:
        if p.exists():
            z = np.load(p)
            out = {k: np.asarray(z[k], dtype=np.float64) for k in
                   ("speech_mean", "speech_var", "silence_mean", "silence_var", "mixed_mean", "mixed_var")}
            for k in out:
                if out[k].shape != (N_MELS,):
                    raise ValueError(f"prior {k} has shape {out[k].shape}, expected ({N_MELS},)")
                if not np.isfinite(out[k]).all():
                    raise ValueError(f"prior {k} has non-finite values")
                if k.endswith("var") and (out[k] < 0).any():
                    raise ValueError(f"prior {k} has negative values")
            out["path"] = str(p)
            meta_p = p.with_name("bo_cmvn_priors_meta.json")
            out["meta"] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            for k in ("n_speech", "n_silence", "n_total", "speech_occupancy"):
                if k in z.files:
                    out[k] = float(z[k])
            return out
    raise FileNotFoundError(f"BO-CMVN priors not found: {cands}")


class BicomponentNormalizer(RunningNormalizer):
    """Two-component speech/silence occupancy normalizer with Bayesian priors.

    See module docstring for the mechanism.  Block schedule and contract are inherited
    unchanged from :class:`RunningNormalizer` (blocks ending at mel 128/192/256/320
    then +128; inclusive block-causal stats; pending partial block; chunk-split
    invariant; sink ``flush()``).  ``self.count`` remains the absolute processed mel
    count (so the boundary schedule is untouched); ``self.mean``/``self.m2`` mirror
    the reconstructed total statistics for introspection.
    """

    name = "bicomponent"
    causal = True

    def __init__(
        self,
        eps: float = 1e-5,
        *,
        mode: str = "soft",
        gate: float = GATE_RAW_MEL_MAX,
        soft_temp: float = 1.0,
        lead_rule: str = "none",
        prior_speech_mean=None,
        prior_speech_var=None,
        prior_silence_mean=None,
        prior_silence_var=None,
        kappa_speech: float = 16.0,
        kappa_silence: float = 8.0,
        occ_a_speech: float = 24.0,
        occ_a_silence: float = 1.0,
        prior_path=None,
    ):
        if mode not in ("hard", "soft"):
            raise ValueError(f"mode must be 'hard' or 'soft', got {mode!r}")
        if lead_rule not in ("none", "exclude_pre_onset"):
            raise ValueError(f"lead_rule must be 'none' or 'exclude_pre_onset', got {lead_rule!r}")
        if not np.isfinite(float(soft_temp)) or float(soft_temp) <= 0.0:
            raise ValueError(f"soft_temp must be > 0, got {soft_temp!r}")
        for nm, val in (("kappa_speech", kappa_speech), ("kappa_silence", kappa_silence),
                        ("occ_a_speech", occ_a_speech), ("occ_a_silence", occ_a_silence)):
            if not np.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{nm} must be finite and >= 0, got {val!r}")
        if float(kappa_speech) + float(kappa_silence) <= 0.0:
            raise ValueError("at least one component pseudo-count must be > 0")
        if float(occ_a_speech) + float(occ_a_silence) <= 0.0:
            raise ValueError("at least one occupancy pseudo-count must be > 0")
        if prior_speech_mean is None or prior_silence_mean is None:
            cal = load_calibration_priors(prior_path)
            prior_speech_mean = cal["speech_mean"] if prior_speech_mean is None else prior_speech_mean
            prior_speech_var = cal["speech_var"] if prior_speech_var is None else prior_speech_var
            prior_silence_mean = cal["silence_mean"] if prior_silence_mean is None else prior_silence_mean
            prior_silence_var = cal["silence_var"] if prior_silence_var is None else prior_silence_var
        if prior_speech_var is None or prior_silence_var is None:
            raise ValueError("prior_speech_var and prior_silence_var are required")
        pm_s = np.asarray(prior_speech_mean, dtype=np.float64).reshape(-1).copy()
        pv_s = np.asarray(prior_speech_var, dtype=np.float64).reshape(-1).copy()
        pm_n = np.asarray(prior_silence_mean, dtype=np.float64).reshape(-1).copy()
        pv_n = np.asarray(prior_silence_var, dtype=np.float64).reshape(-1).copy()
        for nm, a in (("prior_speech_mean", pm_s), ("prior_silence_mean", pm_n)):
            if a.shape != (N_MELS,) or not np.isfinite(a).all():
                raise ValueError(f"{nm} must be finite shape ({N_MELS},), got {a.shape}")
        for nm, a in (("prior_speech_var", pv_s), ("prior_silence_var", pv_n)):
            if a.shape != (N_MELS,) or not np.isfinite(a).all() or (a < 0.0).any():
                raise ValueError(f"{nm} must be finite >= 0 shape ({N_MELS},), got {a.shape}")
        self.mode = str(mode)
        self.gate = float(gate)
        self.soft_temp = float(soft_temp)
        self.lead_rule = str(lead_rule)
        self.prior_speech_mean = pm_s
        self.prior_speech_var = pv_s
        self.prior_silence_mean = pm_n
        self.prior_silence_var = pv_n
        self.kappa_speech = float(kappa_speech)
        self.kappa_silence = float(kappa_silence)
        self.occ_a_speech = float(occ_a_speech)
        self.occ_a_silence = float(occ_a_silence)
        self.prior_path = prior_path
        super().__init__(eps=eps)

    # -- state ---------------------------------------------------------------
    def reset(self) -> None:
        super().reset()  # count=0, mean=0, m2=0, _pending empty
        # component posteriors: pseudo-count + prior
        self.n_s = float(self.kappa_speech)
        self.mean_s = self.prior_speech_mean.copy()
        self.m2_s = self.prior_speech_var * float(self.kappa_speech)
        self.n_n = float(self.kappa_silence)
        self.mean_n = self.prior_silence_mean.copy()
        self.m2_n = self.prior_silence_var * float(self.kappa_silence)
        # occupancy counts (Bayesian pseudo-counts + accumulated occupancy weights)
        self.occ_s = float(self.occ_a_speech)
        self.occ_n = float(self.occ_a_silence)
        self.started = False
        self.n_blocks = 0
        self.n_lead_blocks_excluded = 0
        self.n_lead_frames_excluded = 0
        self.n_frames_weight_speech = 0.0
        self.n_frames_weight_silence = 0.0
        self.last_pi_speech = float(self.occ_s / (self.occ_s + self.occ_n))
        self.last_pi_trace: list[float] = []

    # -- weights / reconstruction -------------------------------------------
    def _speech_weights(self, scores: np.ndarray) -> np.ndarray:
        if self.mode == "hard":
            return (scores > self.gate).astype(np.float64)
        z = np.clip((np.asarray(scores, dtype=np.float64) - self.gate) / self.soft_temp, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _weighted_merge(n: float, mean: np.ndarray, m2: np.ndarray, x: np.ndarray, w: np.ndarray):
        W = float(w.sum())
        if W <= _WEIGHT_EPS:
            return n, mean, m2
        bmean = (x @ w) / W
        diff = x - bmean[:, None]
        bm2 = (diff * diff) @ w
        n1 = n + W
        delta = bmean - mean
        mean_new = mean + delta * (W / n1)
        m2_new = m2 + bm2 + delta * delta * (n * W / n1)
        return n1, mean_new, np.maximum(m2_new, 0.0)

    def _total_stats(self):
        occ_tot = self.occ_s + self.occ_n
        if occ_tot <= 0.0:  # defensive: no occupancy prior at all -> fall back to component counts
            occ_s = self.n_s
            occ_n = self.n_n
            occ_tot = occ_s + occ_n
            pi_s = occ_s / occ_tot if occ_tot > 0.0 else 0.5
        else:
            pi_s = self.occ_s / occ_tot
        pi_n = 1.0 - pi_s
        var_s = self.m2_s / self.n_s if self.n_s > 0.0 else self.prior_speech_var
        var_n = self.m2_n / self.n_n if self.n_n > 0.0 else self.prior_silence_var
        var_s = np.maximum(var_s, 0.0)
        var_n = np.maximum(var_n, 0.0)
        mu = pi_s * self.mean_s + pi_n * self.mean_n
        var = pi_s * var_s + pi_n * var_n + (pi_s * pi_n) * (self.mean_s - self.mean_n) ** 2
        return mu, np.maximum(var, 0.0), float(pi_s)

    # -- block processing ----------------------------------------------------
    def _process_block(self, block: np.ndarray) -> np.ndarray:
        x = np.asarray(block, dtype=np.float64)
        m = x.shape[1]
        if m == 0:
            return np.zeros((N_MELS, 0), dtype=np.float32)
        scores = x.max(axis=0)
        self.n_blocks += 1

        if self.mode == "hard":
            w_s_all = (scores > self.gate).astype(np.float64)
        else:
            w_s_all = self._speech_weights(scores)

        if self.lead_rule == "exclude_pre_onset" and not self.started:
            active = scores > self.gate
            if not active.any():
                # leading all-silent block: trains N component only, excluded from occupancy
                self.n_n, self.mean_n, self.m2_n = self._weighted_merge(
                    self.n_n, self.mean_n, self.m2_n, x, np.ones(m, dtype=np.float64))
                self.n_lead_blocks_excluded += 1
                self.n_lead_frames_excluded += m
                return self._normalize_block(x, m)
            onset = int(np.argmax(active))
            if onset > 0:
                xn = x[:, :onset]
                self.n_n, self.mean_n, self.m2_n = self._weighted_merge(
                    self.n_n, self.mean_n, self.m2_n, xn, np.ones(onset, dtype=np.float64))
                self.n_lead_frames_excluded += onset
            xr = x[:, onset:]
            w_s = w_s_all[onset:]
            w_n = 1.0 - w_s
            self.n_s, self.mean_s, self.m2_s = self._weighted_merge(self.n_s, self.mean_s, self.m2_s, xr, w_s)
            self.n_n, self.mean_n, self.m2_n = self._weighted_merge(self.n_n, self.mean_n, self.m2_n, xr, w_n)
            self.occ_s += float(w_s.sum())
            self.occ_n += float(w_n.sum())
            self.n_frames_weight_speech += float(w_s.sum())
            self.n_frames_weight_silence += float(w_n.sum())
            self.started = True
        else:
            w_s = w_s_all
            w_n = 1.0 - w_s
            self.n_s, self.mean_s, self.m2_s = self._weighted_merge(self.n_s, self.mean_s, self.m2_s, x, w_s)
            self.n_n, self.mean_n, self.m2_n = self._weighted_merge(self.n_n, self.mean_n, self.m2_n, x, w_n)
            self.occ_s += float(w_s.sum())
            self.occ_n += float(w_n.sum())
            self.n_frames_weight_speech += float(w_s.sum())
            self.n_frames_weight_silence += float(w_n.sum())
            if self.mode == "hard" and bool((scores > self.gate).any()):
                self.started = True

        return self._normalize_block(x, m)

    def _normalize_block(self, x: np.ndarray, m: int) -> np.ndarray:
        mu, var, pi_s = self._total_stats()
        self.last_pi_speech = pi_s
        self.last_pi_trace.append(pi_s)
        denom = np.sqrt(var) + self.eps
        out = ((x - mu[:, None]) / denom[:, None]).astype(np.float32)
        # keep RunningNormalizer introspection fields consistent (count == absolute position)
        self.count += m
        self.mean = mu.copy()
        self.m2 = var * float(self.count)
        return out

    # -- diagnostics ---------------------------------------------------------
    def stats(self) -> dict:
        mu, var, pi_s = self._total_stats()
        return {
            "mode": self.mode, "lead_rule": self.lead_rule,
            "n_blocks": self.n_blocks, "lead_blocks_excluded": self.n_lead_blocks_excluded,
            "lead_frames_excluded": self.n_lead_frames_excluded,
            "count_frames": int(self.count),
            "n_s": float(self.n_s), "n_n": float(self.n_n),
            "occ_s": float(self.occ_s), "occ_n": float(self.occ_n),
            "pi_speech_final": float(pi_s),
            "weight_speech": float(self.n_frames_weight_speech),
            "weight_silence": float(self.n_frames_weight_silence),
            "total_mean_abs_mean": float(np.mean(np.abs(mu))),
            "total_std_median": float(np.median(np.sqrt(var))),
            "pi_trace": [round(float(p), 3) for p in self.last_pi_trace],
        }


# ---------------------------------------------------------------------------
# screened variant registry (wave-13 BO-CMVN screen)
# ---------------------------------------------------------------------------
# Priors: bo_cmvn_priors.npz (12 held-out test-clean clips idx 150+221*k, k=0..11;
# disjoint from eval clean 0..89 and other 0..89).  Occupancy prior 24:1 (~96% speech,
# matching clean read-speech speech fraction) and weak component pseudo-counts
# (kappa_S=16, kappa_N=8) are deliberately kept << 128 (cum_prior hurt clean90).
VARIANT_CONFIGS: dict[str, dict] = {
    "bo_hard_prior": dict(
        mode="hard", lead_rule="none", kappa_speech=16.0, kappa_silence=8.0,
        occ_a_speech=16.0, occ_a_silence=4.0,
        desc="BO-CMVN hard gate (>-12) + component priors + occupancy prior 16:4, no leading special-case",
    ),
    "bo_soft_occ": dict(
        mode="soft", soft_temp=1.0, lead_rule="none", kappa_speech=16.0, kappa_silence=8.0,
        occ_a_speech=24.0, occ_a_silence=4.0,
        desc="BO-CMVN soft posterior occupancy (sigmoid temp=1) + component priors + occupancy prior 24:4",
    ),
    "bo_lead": dict(
        mode="soft", soft_temp=1.0, lead_rule="exclude_pre_onset", kappa_speech=16.0,
        kappa_silence=8.0, occ_a_speech=24.0, occ_a_silence=1.0,
        desc="BO-CMVN gated-leading-silence (pre-onset excluded from occupancy, N stats still updated) + soft occupancy + priors 24:1",
    ),
}


def build_bocmvn(name: str, eps: float = 1e-5) -> BicomponentNormalizer:
    if name not in VARIANT_CONFIGS:
        raise ValueError(f"unknown BO-CMVN variant {name!r}; choose from {sorted(VARIANT_CONFIGS)}")
    kw = dict(VARIANT_CONFIGS[name])
    kw.pop("desc", None)
    return BicomponentNormalizer(eps=eps, **kw)
