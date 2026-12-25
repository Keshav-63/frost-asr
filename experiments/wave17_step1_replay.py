#!/usr/bin/env python3
"""Wave-17 Step 1: zero-ORT punctuation/case-safe LA replay + contract-compliant scoring.

Reads ``results/wave16_exp11_sliding_prefix.json`` and replays the saved tick observation
stream (``ticks[].observation_text``) with a deterministic word-level LocalAgreement policy:

* punctuation/case-stripped word keys are used **only for commit reconciliation**, never
  for HF WER scoring; genuine word substitutions are never normalized away;
* committed words are append-only and reconcile punctuation/case only at turn_final;
* EOS flushes the valid remaining final-observation tail after the last exact committed
  word match while preserving all irreversible committed words.

Scoring follows ``docs/wave17_research/EVALUATION_CONTRACT.md``:

* PRIMARY metric for raw text is ``experiments.wave17_eval_contract.hf_wer`` (HF/jiwer
  ``wer_default``, case/punctuation preserved); legacy Whisper-proxy scores are reported
  separately and never mixed with HF units;
* mid-utterance ticks use ``0 < prefix_end_s < duration`` (EOS/horizon ticks excluded).
  A frozen candidate-independent reference timeline is required for prefix WER. The
  source artifact has none, so ``prefix_wer`` is null + reason and Bruguier PWER is
  reported separately (never called WER, never compared numerically to final WER);
* ``ticks[].observation_text`` is the saved model observation, not necessarily the actual
  historical LA display. Replay-derived visible/preview text is persisted per tick and
  explicitly labeled as a replay proxy;
* Exp 1.1 is unpaced, so acoustic/paced lag and Cov(0.56 s) are null + reason with
  ``gate_eligible=false``. Only a tick-clock compute-backlog diagnostic is emitted (not
  word lag/coverage);
* UPWR/UPSR follow Shangguan et al. 2020 exactly (unstable words / total final words,
  revised segments / total utterances; ranges [0, inf); Table-1 self-test included);
* ICE requires a frozen offline transcript anchor, which is absent; ICE is marked
  unavailable rather than substituting the candidate's own final text;
* the legacy 4.5% replay-unlock threshold is labeled Whisper-proxy/diagnostic only, and
  primary HF metrics plus re-baseline fields are reported.

No ONNX Runtime session, inference, HeavyLock, or fitted parameter is used.  Scoring is
isolated behind :class:`HfWerScorer` (primary) and :class:`WhisperProxyLegacyScorer`
(legacy) so official eval auditing can rescore raw stored texts without mixing units.

Example (from repo root)::

  python experiments/wave17_step1_replay.py
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import platform
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402  (no ORT import at module load)
from experiments import wave17_eval_contract as ec  # noqa: E402

EXPERIMENT_ID = "wave17_step1_exp11_replay"
DEFAULT_INPUT = "results/wave16_exp11_sliding_prefix.json"
DEFAULT_OUTPUT = "results/wave17_step1_exp11_replay.json"
DEFAULT_MID_H_RIGHTS = "0,2,4,6"
DEFAULT_LA_K = 2
DEFAULT_HOLDBACK = 0
LEGACY_UNLOCK_THRESHOLD_PERCENT = 4.5
EPS = 1e-9

_EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$", flags=re.UNICODE)
_SHANGGUAN_TOKEN_RE = re.compile(r"\w+(?:['’\-]\w+)*|[^\w\s]", flags=re.UNICODE)


# ---------------------------------------------------------------------------
# Word tokenization and punctuation/case-safe comparison keys (reconciliation only)
# ---------------------------------------------------------------------------
def word_key(raw_word: str) -> str:
    """Casefold + strip leading/trailing non-word chars; keep internal apostrophes/hyphens."""
    return _EDGE_PUNCT_RE.sub("", str(raw_word).casefold())


def tokenize_words(text: Optional[str]) -> list[tuple[str, str]]:
    """Return ``[(raw_display_word, comparison_key), ...]``; punctuation-only tokens dropped."""
    out: list[tuple[str, str]] = []
    for raw in str(text or "").split():
        key = word_key(raw)
        if key:
            out.append((raw, key))
    return out


def keys_of(text: Optional[str]) -> list[str]:
    return [key for _raw, key in tokenize_words(text)]


def join_words(words: Sequence[str]) -> str:
    return " ".join(str(w) for w in words)


def lcp_len(a: Sequence[Any], b: Sequence[Any]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    xs = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not xs:
        return None
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0,1], got {q}")
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def lag_stats(values: Sequence[float]) -> dict:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not xs:
        return {"n": 0, "mean_s": None, "p50_s": None, "p95_s": None, "max_s": None}
    return {
        "n": len(xs),
        "mean_s": round(sum(xs) / len(xs), 6),
        "p50_s": round(float(percentile(xs, 0.50)), 6),
        "p95_s": round(float(percentile(xs, 0.95)), 6),
        "max_s": round(max(xs), 6),
    }


# ---------------------------------------------------------------------------
# Shangguan et al. 2020 instability metrics (UPWR / UPSR)
# ---------------------------------------------------------------------------
def shangguan_tokens(text: Optional[str]) -> list[str]:
    """Case-sensitive word+punctuation tokens used by Shangguan instability metrics.

    Punctuation is a separate token (``Here,`` -> ``Here`` + ``,``), words keep internal
    apostrophes/hyphens.  This reproduces Table 1 of Shangguan et al. (Interspeech 2020).
    """
    return _SHANGGUAN_TOKEN_RE.findall(str(text or ""))


def shangguan_transitions(partial_tokens: Sequence[Sequence[str]],
                          final_tokens: Sequence[str]) -> dict:
    """Exact Shangguan UPWR/UPSR transition counts over partials followed by the final hypothesis.

    A segment is revised/unstable when the previous segment is not a prefix of the new one.
    Its unstable words are all words of the **previous** segment from the first change onward
    (``len(prev) - lcp(prev, cur)``).  UPWR divides total unstable words by total final
    hypothesis words; UPSR divides unstable segments by utterances.  Neither is clipped.
    """
    sequences = [list(p) for p in partial_tokens] + [list(final_tokens)]
    per_segment_unstable: list[int] = []
    per_segment_revised: list[bool] = []
    prev: Optional[list[str]] = None
    unstable_words = 0
    unstable_segments = 0
    for seq in sequences:
        if prev is None:
            u = 0
            revised = False
        else:
            k = lcp_len(prev, seq)
            if k < len(prev):
                u = len(prev) - k
                revised = True
            else:
                u = 0
                revised = False
        per_segment_unstable.append(u)
        per_segment_revised.append(revised)
        unstable_words += u
        unstable_segments += int(revised)
        prev = seq
    return {
        "unstable_words": int(unstable_words),
        "unstable_segments": int(unstable_segments),
        "per_segment_unstable": per_segment_unstable,
        "per_segment_revised": per_segment_revised,
        "n_segments_including_final": len(sequences),
        "final_words": len(final_tokens),
    }


def shangguan_table1_selftest() -> dict:
    """Reproduce Table 1 of Shangguan et al. 2020: 11 unstable words, 9 final words, 5 revised segments."""
    segments = [
        "Here",
        "Here come",
        "Here comma",
        "Here,",
        "Here, Lived a man who",
        "Here, lived a man who sell",
        "Here, lived a man who sell two seeds",
        "Here, lived a man who sell 2 seeds",
        "Here, lived a man who sailed to sea",
    ]
    final_text = "Here, lived a man who sailed to sea"
    partials = [shangguan_tokens(s) for s in segments]
    final_tokens = shangguan_tokens(final_text)
    out = shangguan_transitions(partials, final_tokens)
    # In Table 1 the 5 revised transitions occur entering segments 3, 4, 6, 8, 9; final == seg 9.
    out["segment_unstable"] = out["per_segment_unstable"][: len(segments)]
    out["n_final_tokens"] = len(final_tokens)
    out["upwr"] = round(out["unstable_words"] / len(final_tokens), 6) if final_tokens else None
    out["upsr"] = round(out["unstable_segments"] / 1.0, 6)  # one utterance
    out["expected"] = {
        "segment_unstable": [0, 0, 1, 1, 0, 4, 0, 2, 3],
        "unstable_words": 11,
        "final_words": 9,
        "unstable_segments": 5,
        "upwr": round(11 / 9, 6),
        "upsr": 5.0,
    }
    out["ok"] = bool(
        out["segment_unstable"] == out["expected"]["segment_unstable"]
        and out["unstable_words"] == 11
        and len(final_tokens) == 9
        and out["unstable_segments"] == 5
    )
    return out


# ---------------------------------------------------------------------------
# Word-sequence alignment helpers
# ---------------------------------------------------------------------------
def align_max_matches(a: Sequence[str], b: Sequence[str]) -> tuple[int, list[tuple[int, int]]]:
    """Global Levenshtein alignment minimizing edits, then maximizing exact matches.

    Returns ``(edit_cost, [(i, j), ...])`` exact-match pairs in increasing order.
    Deterministic backtrace prefers diagonal, then deletion from ``a``, then insertion from ``b``.
    """
    n, m = len(a), len(b)
    inf = 10**9
    dp = [[(inf, 0)] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0)
    for i in range(1, n + 1):
        dp[i][0] = (i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0)
    for i in range(1, n + 1):
        ai = a[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            diag = prev[j - 1]
            best = (diag[0], diag[1] - 1) if ai == b[j - 1] else (diag[0] + 1, diag[1])
            cand_up = (prev[j][0] + 1, prev[j][1])
            if cand_up < best:
                best = cand_up
            left = row[j - 1]
            cand_left = (left[0] + 1, left[1])
            if cand_left < best:
                best = cand_left
            row[j] = best
    i, j = n, m
    pairs: list[tuple[int, int]] = []
    while i > 0 or j > 0:
        cur = dp[i][j]
        if i > 0 and j > 0:
            diag = dp[i - 1][j - 1]
            cand = ((diag[0], diag[1] - 1) if a[i - 1] == b[j - 1]
                    else (diag[0] + 1, diag[1]))
            if cur == cand:
                if a[i - 1] == b[j - 1]:
                    pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and cur == (dp[i - 1][j][0] + 1, dp[i - 1][j][1]):
            i -= 1
            continue
        j -= 1
    pairs.reverse()
    return int(dp[n][m][0]), pairs


def min_prefix_edit_distance(hyp_tokens: Sequence[str], ref_tokens: Sequence[str]) -> int:
    """Bruguier PWER building block: min word-edit distance over all reference prefixes."""
    n, m = len(hyp_tokens), len(ref_tokens)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        ai = hyp_tokens[i - 1]
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            sub = prev[j - 1] + (ai != ref_tokens[j - 1])
            dele = prev[j] + 1
            ins = cur[j - 1] + 1
            best = sub
            if dele < best:
                best = dele
            if ins < best:
                best = ins
            cur[j] = best
        prev = cur
    return int(min(prev)) if prev else 0


def edit_distance_tokens(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> int:
    """Unit-cost word Levenshtein distance (same semantics as HF wer_default counting)."""
    # Use the HF contract directly for raw whitespace tokens so PWER final partial agrees with HF.
    if not ref_tokens and not hyp_tokens:
        return 0
    return int(ec.hf_wer_per_utterance(" ".join(ref_tokens), " ".join(hyp_tokens))["edits"])


# ---------------------------------------------------------------------------
# Frozen candidate-independent reference timeline (prefix WER)
# ---------------------------------------------------------------------------
def extract_frozen_timeline(row: dict, ref_word_count: int) -> tuple[Optional[dict], Optional[str]]:
    """Validate an optional frozen candidate-independent reference word-end timeline.

    Expected (optional) row field::

        "frozen_reference_timeline": {
            "alignment_clock": "acoustic_forced" | "model_clock_frozen_offline",
            "word_ends_s": [float, ...]  # length == raw HF reference word count, nondecreasing
        }

    The Exp 1.1 artifact has no such field, so the real run returns ``(None, reason)``.
    """
    timeline = row.get("frozen_reference_timeline")
    if timeline is None:
        return None, "no frozen candidate-independent reference timeline in source row"
    if not isinstance(timeline, dict):
        return None, "frozen_reference_timeline is not a dict"
    clock = str(timeline.get("alignment_clock", ""))
    if clock not in ("acoustic_forced", "model_clock_frozen_offline"):
        return None, f"unsupported/absent frozen timeline alignment_clock={clock!r}"
    ends = timeline.get("word_ends_s")
    if not isinstance(ends, list) or len(ends) != int(ref_word_count):
        return None, (
            f"frozen timeline word_ends_s length {len(ends) if isinstance(ends, list) else 'invalid'} "
            f"!= reference raw word count {ref_word_count}"
        )
    vals: list[float] = []
    for idx, value in enumerate(ends):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None, f"frozen timeline word_ends_s[{idx}] not numeric"
        if not math.isfinite(v) or v < 0.0:
            return None, f"frozen timeline word_ends_s[{idx}] must be finite >= 0"
        if vals and v < vals[-1] - EPS:
            return None, f"frozen timeline word_ends_s not nondecreasing at index {idx}"
        vals.append(v)
    return {"alignment_clock": clock, "word_ends_s": vals}, None


def due_reference_count(word_ends_s: Sequence[float], prefix_end_s: float) -> int:
    """Number of frozen reference words due at audio cutoff ``prefix_end_s`` (end <= cutoff)."""
    return int(bisect.bisect_right(list(word_ends_s), float(prefix_end_s) + EPS))


# ---------------------------------------------------------------------------
# Isolated scoring: PRIMARY official OASR WER; SECONDARY raw HF evaluate; LEGACY Whisper-proxy
# ---------------------------------------------------------------------------
class OasrWerScorer:
    """PRIMARY official Hugging Face Open ASR Leaderboard scorer (EnglishTextNormalizer + kaldialign)."""

    name = ec.OASR_SCORER_NAME
    unit = "fraction (pooled_wer) / percent (pooled_wer_percent)"

    def score(self, ref_text: str, hyp_text: str) -> dict:
        return ec.oasr_wer_per_utterance(str(ref_text or ""), str(hyp_text or ""))

    def metadata(self) -> dict:
        return {
            "name": ec.OASR_SCORER_NAME,
            "role": "PRIMARY_GATE_AND_REBASELINE",
            "implementation": (
                "wave17_eval_contract.oasr_wer / oasr_wer_per_utterance / pooled_oasr_wer_from_rows "
                "(official EnglishTextNormalizer + kaldialign merge_compounds=True)"
            ),
            "normalizer_revision": ec.OASR_NORMALIZER_REVISION,
            "protocol": (
                "EnglishTextNormalizer on reference and hypothesis, kaldialign.edit_distance with "
                "merge_compounds=True (white paper == whitepaper), pooled micro (S+D+I)/N; manifest "
                "crosscheck via oasr_wer(...). Used for all gate, unlock, rebaseline and delta fields."
            ),
            "units": "fraction *_wer; percentage *_wer_percent; pooled micro primary",
        }


class RawHfWerScorer:
    """SECONDARY raw Hugging Face evaluate/jiwer diagnostic (case/punctuation preserved; NOT gate)."""

    name = "raw_hf_evaluate"
    unit = "fraction (pooled_wer) / percent (pooled_wer_percent)"

    def score(self, ref_text: str, hyp_text: str) -> dict:
        return ec.hf_wer_per_utterance(str(ref_text or ""), str(hyp_text or ""))

    def metadata(self) -> dict:
        return {
            "name": self.name,
            "underlying_scorer": ec.SCORER_NAME,
            "role": "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE",
            "implementation": (
                "wave17_eval_contract.hf_wer / hf_wer_per_utterance / pooled_hf_wer_from_rows "
                "via jiwer.process_words"
            ),
            "transform": ec.TRANSFORM_NAME,
            "raw_text_contract": (
                "Raw text only; whitespace split, case and punctuation preserved. Commit-reconciliation "
                "punctuation/case stripping is NEVER applied to any scorer. Raw HF is retained only under "
                "raw_hf_evaluate diagnostics and is never used for gates, unlock, rebaseline or deltas."
            ),
            "units": "fractions *_wer; percentages *_wer_percent; diagnostic only",
        }


class WhisperProxyLegacyScorer:
    """LEGACY comparison scorer using exp1a.wer_counts; never mixed with OASR or raw HF units."""

    name = "whisper_proxy_legacy"
    unit = "percent (legacy only)"

    def __init__(self, normalizer=None):
        if normalizer is None:
            raise RuntimeError(
                "Whisper normalizer unavailable: refusing silent fallback for legacy Whisper-proxy "
                "comparison (EVALUATION_CONTRACT requires explicit normalizer / fail loudly)"
            )
        self.normalizer = normalizer

    def score(self, ref_text: str, hyp_text: str) -> dict:
        counts = e1a.wer_counts(str(ref_text or ""), str(hyp_text or ""), self.normalizer)
        return {
            "edits": int(counts["edits"]),
            "words": int(counts["words"]),
            "penalty": int(counts["penalty"]),
            "wer_percent": round(100.0 * int(counts["edits"]) / int(counts["words"]), 6)
            if int(counts["words"]) else None,
        }

    def metadata(self) -> dict:
        return {
            "name": self.name,
            "role": "LEGACY_ONLY_NOT_PRIMARY",
            "implementation": "experiments.exp1a_lookahead.wer_counts with Whisper EnglishTextNormalizer",
            "normalizer_available": True,
            "units": "percent (legacy Whisper-proxy); never substitute for OASR WER or subtract in pp from OASR",
        }


def build_scorers() -> tuple[OasrWerScorer, RawHfWerScorer, WhisperProxyLegacyScorer]:
    legacy = WhisperProxyLegacyScorer(e1a.get_whisper_normalizer())
    return OasrWerScorer(), RawHfWerScorer(), legacy


def pool_oasr_rows(rows: Sequence[dict], *, scope_note: str = "") -> dict:
    """Pool OASR per-utterance/per-tick count rows via shared contract (primary; no units mixing)."""
    try:
        pooled = ec.pooled_oasr_wer_from_rows(rows)
    except ValueError as exc:
        return {
            "scorer": ec.OASR_SCORER_NAME,
            "available": False,
            "pooled_wer": None,
            "pooled_wer_percent": None,
            "error": str(exc),
            "scope_note": scope_note,
        }
    out = {k: v for k, v in pooled.items() if k != "utterances"}
    out["available"] = True
    if scope_note:
        out["scope_note"] = scope_note
    return out


def pool_oasr_count_rows(rows: Sequence[dict], *, scope_note: str = "") -> dict:
    """Pool OASR count dicts (S,D,I,H,N,edits) with official OASR scorer metadata."""
    total = {k: sum(int(r.get(k, 0)) for r in rows) for k in ("S", "D", "I", "H", "N")}
    edits = sum(int(r.get("edits", r.get("S", 0) + r.get("D", 0) + r.get("I", 0))) for r in rows)
    n_ref = int(total["N"])
    if n_ref == 0:
        return {
            "scorer": ec.OASR_SCORER_NAME, "available": False, "pooled_wer": None,
            "pooled_wer_percent": None,
            "error": "OASR WER undefined: zero normalized reference words",
            "scope_note": scope_note,
        }
    return {
        "scorer": ec.OASR_SCORER_NAME,
        "implementation": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
        "normalizer_revision": ec.OASR_NORMALIZER_REVISION,
        "available": True,
        **total,
        "edits": int(edits),
        "pooled_wer": edits / n_ref,
        "pooled_wer_percent": 100.0 * edits / n_ref,
        "n_rows": len(rows),
        "n_empty_ref": sum(1 for r in rows if int(r.get("N", 0)) == 0),
        "scope_note": scope_note,
    }


def pool_raw_hf_rows(rows: Sequence[dict], *, scope_note: str = "") -> dict:
    """Pool secondary raw HF evaluate count rows (diagnostic only; never gate/rebaseline)."""
    try:
        pooled = ec.pooled_hf_wer_from_rows(rows)
    except ValueError as exc:
        return {
            "scorer": ec.SCORER_NAME,
            "role": "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE",
            "available": False,
            "pooled_wer": None,
            "pooled_wer_percent": None,
            "error": str(exc),
            "scope_note": scope_note,
        }
    out = {k: v for k, v in pooled.items() if k != "utterances"}
    out["role"] = "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE"
    out["available"] = True
    if scope_note:
        out["scope_note"] = scope_note
    return out


def pool_legacy_rows(rows: Sequence[dict], *, scope_note: str = "") -> dict:
    edits = sum(int(r.get("edits", 0)) for r in rows)
    words = sum(int(r.get("words", 0)) for r in rows)
    penalty = sum(int(r.get("penalty", 0)) for r in rows)
    return {
        "scorer": "whisper_proxy_legacy",
        "role": "LEGACY_ONLY_NOT_PRIMARY",
        "edits": edits,
        "words": words,
        "penalty": penalty,
        "wer_percent": round(100.0 * edits / words, 6) if words else None,
        "n_rows": len(rows),
        "scope_note": scope_note,
    }


# ---------------------------------------------------------------------------
# Deterministic punctuation/case-safe LA replay
# ---------------------------------------------------------------------------
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_row(row: dict, index: int = 0) -> None:
    rid = row.get("row_id", f"row[{index}]") if isinstance(row, dict) else f"row[{index}]"
    _require(isinstance(row, dict), f"{rid}: row must be a dict")
    for field in ("row_id", "config_id", "dataset", "key", "ref", "dur_s", "final_text", "ticks", "config"):
        _require(field in row, f"{rid}: missing field {field!r}")
    _require(isinstance(row["ticks"], list) and len(row["ticks"]) > 0, f"{rid}: ticks must be non-empty list")
    dur = float(row["dur_s"])
    _require(math.isfinite(dur) and dur > 0.0, f"{rid}: dur_s must be finite > 0")
    cfg = row["config"]
    _require(isinstance(cfg, dict), f"{rid}: config must be a dict")
    _require(int(cfg.get("h_right", -1)) >= 0, f"{rid}: config.h_right missing/invalid")
    for ti, tick in enumerate(row["ticks"]):
        _require(isinstance(tick, dict), f"{rid}: tick {ti} must be a dict")
        for field in ("tick", "now_s", "pass_s", "prefix_end_s", "observation_text"):
            _require(field in tick, f"{rid}: tick {ti} missing {field!r}")
        for field in ("now_s", "pass_s", "prefix_end_s"):
            val = float(tick[field])
            _require(math.isfinite(val), f"{rid}: tick {ti} {field} must be finite")
        _require(float(tick["pass_s"]) >= 0.0, f"{rid}: tick {ti} pass_s < 0")
        _require(float(tick["prefix_end_s"]) >= 0.0, f"{rid}: tick {ti} prefix_end_s < 0")


def replay_row(row: dict, *, la_k: Optional[int] = None, holdback: Optional[int] = None) -> dict:
    """Replay one row's saved tick observations with word-level punctuation/case-safe LA."""
    validate_row(row)
    cfg = row["config"]
    la_k = int(cfg.get("la_k", DEFAULT_LA_K)) if la_k is None else int(la_k)
    holdback = int(cfg.get("holdback", DEFAULT_HOLDBACK)) if holdback is None else int(holdback)
    _require(la_k >= 1, "la_k must be >= 1")
    _require(holdback >= 0, "holdback must be >= 0")

    ticks = row["ticks"]
    history: list[list[str]] = []
    committed_raw: list[str] = []
    committed_key: list[str] = []
    committed_meta: list[dict] = []
    tick_records: list[dict] = []
    obs_conflict_ticks = 0
    genuine_sub_conflict_ticks = 0
    truncation_conflict_ticks = 0

    for ti, source in enumerate(ticks):
        now_s = float(source["now_s"])
        pass_s = float(source["pass_s"])
        prefix_end_s = float(source["prefix_end_s"])
        obs = tokenize_words(source.get("observation_text", ""))
        obs_raw = [raw for raw, _key in obs]
        obs_key = [key for _raw, key in obs]

        history.append(obs_key)
        if len(history) > la_k:
            history.pop(0)
        if len(history) == la_k:
            common = len(obs_key)
            for previous in history:
                common = min(common, lcp_len(previous, obs_key))
            stable_len = max(0, common - holdback)
        else:
            stable_len = 0

        p = lcp_len(committed_key, obs_key)
        aligned = p == len(committed_key)
        genuine = bool(not aligned and len(obs_key) > p)
        truncation = bool(not aligned and not genuine)
        if not aligned:
            obs_conflict_ticks += 1
            if genuine:
                genuine_sub_conflict_ticks += 1
            else:
                truncation_conflict_ticks += 1

        new_committed = 0
        if aligned and stable_len > len(committed_key):
            for idx in range(len(committed_key), stable_len):
                committed_raw.append(obs_raw[idx])
                committed_key.append(obs_key[idx])
                committed_meta.append({
                    "tick": int(source["tick"]),
                    "tick_index": ti,
                    "now_s": now_s,
                    "pass_s": pass_s,
                    "finish_s": now_s + pass_s,
                    "prefix_end_s": prefix_end_s,
                    "obs_index": idx,
                })
                new_committed += 1

        if aligned:
            preview_raw = obs_raw[len(committed_key):]
            preview_key = obs_key[len(committed_key):]
        else:
            preview_raw = []
            preview_key = []
        visible_raw = committed_raw + preview_raw
        visible_key = committed_key + preview_key
        tick_records.append({
            "tick": int(source["tick"]),
            "now_s": now_s,
            "pass_s": pass_s,
            "enc_s": float(source.get("enc_s", 0.0) or 0.0),
            "dec_s": float(source.get("dec_s", 0.0) or 0.0),
            "prefix_end_s": prefix_end_s,
            "left_anchor_s": float(source.get("left_anchor_s", 0.0) or 0.0),
            "raw_start": int(source.get("raw_start", 0) or 0),
            "raw_end": int(source.get("raw_end", 0) or 0),
            "n_active_tokens": int(source.get("n_active_tokens", 0) or 0),
            "n_carry_tokens": int(source.get("n_carry_tokens", 0) or 0),
            "finish_s": now_s + pass_s,
            "obs_raw": obs_raw,
            "obs_key": obs_key,
            "obs_text": join_words(obs_raw),
            "stable_len": int(stable_len),
            "lcp_committed": int(p),
            "aligned_with_committed": bool(aligned),
            "observation_conflict": bool(not aligned),
            "genuine_substitution_conflict": genuine,
            "truncation_conflict": truncation,
            "new_committed": int(new_committed),
            "committed_after_len": len(committed_key),
            "preview_raw": preview_raw,
            "preview_key": preview_key,
            "preview_text": join_words(preview_raw),
            "visible_raw": visible_raw,
            "visible_key": visible_key,
            "visible_text": join_words(visible_raw),
        })

    # EOS / turn_final: last tick observation_text is the authoritative full final decode.
    eos_text = str(ticks[-1].get("observation_text", ""))
    eos_words = tokenize_words(eos_text)
    eos_raw = [raw for raw, _key in eos_words]
    eos_key = [key for _raw, key in eos_words]
    align_cost, match_pairs = align_max_matches(committed_key, eos_key)
    tail_start = (match_pairs[-1][1] + 1) if match_pairs else 0
    matched_final_for_committed = {ci: fj for ci, fj in match_pairs}
    matched_final_indexes = {fj for _ci, fj in match_pairs}
    prefix_display = [
        eos_raw[matched_final_for_committed[i]] if i in matched_final_for_committed else committed_raw[i]
        for i in range(len(committed_key))
    ]
    flushed_raw = eos_raw[tail_start:]
    flushed_key = eos_key[tail_start:]
    final_committed_raw = prefix_display + flushed_raw
    final_committed_key = committed_key + flushed_key
    skipped_prefix_words = sum(1 for j in range(tail_start) if j not in matched_final_indexes)
    eos_lcp = lcp_len(committed_key, eos_key)

    return {
        "row_id": str(row["row_id"]),
        "config_id": str(row["config_id"]),
        "dataset": str(row["dataset"]),
        "key": str(row["key"]),
        "ref": str(row.get("ref") or ""),
        "final_text": str(row.get("final_text") or ""),
        "legacy_commit_text": str(row.get("commit_text") or ""),
        "legacy_eos_conflict": bool(row.get("eos_conflict", False)),
        "la_k": int(la_k),
        "holdback": int(holdback),
        "committed_raw": committed_raw,
        "committed_key": committed_key,
        "committed_meta": committed_meta,
        "ticks": tick_records,
        "stats": {
            "obs_conflict_ticks": int(obs_conflict_ticks),
            "genuine_sub_conflict_ticks": int(genuine_sub_conflict_ticks),
            "truncation_conflict_ticks": int(truncation_conflict_ticks),
        },
        "eos": {
            "obs_raw": eos_raw,
            "obs_key": eos_key,
            "alignment_cost": int(align_cost),
            "matched_pairs": int(len(match_pairs)),
            "tail_start": int(tail_start),
            "flushed_raw": flushed_raw,
            "flushed_key": flushed_key,
            "skipped_prefix_words": int(skipped_prefix_words),
            "final_committed_raw": final_committed_raw,
            "final_committed_key": final_committed_key,
            "eos_lcp": int(eos_lcp),
            "eos_strict_prefix": bool(eos_lcp == len(committed_key)),
            "eos_prefix_conflict": bool(eos_lcp < len(committed_key)),
            "final_text_matches_last_tick_obs": bool(eos_text == str(row.get("final_text") or "")),
            "pre_eos_committed_raw": list(committed_raw),
            "pre_eos_committed_key": list(committed_key),
        },
    }


# ---------------------------------------------------------------------------
# Per-utterance evaluation (contract-compliant)
# ---------------------------------------------------------------------------
def _init_mid_variant_acc() -> dict:
    return {
        "n_ticks": 0,
        "prefix_wer_S": 0, "prefix_wer_D": 0, "prefix_wer_I": 0,
        "prefix_wer_H": 0, "prefix_wer_N": 0, "prefix_wer_edits": 0,
        "prefix_wer_n_ticks": 0, "prefix_wer_n_empty_ref": 0,
        "pwer_nonfinal_sum_edits": 0,
    }


def _acc_pwer_only(acc: dict, min_edits: int) -> None:
    acc["n_ticks"] += 1
    acc["pwer_nonfinal_sum_edits"] += int(min_edits)


def _acc_prefix_hf_counts(acc: dict, hf_row: dict) -> None:
    acc["prefix_wer_n_ticks"] += 1
    if int(hf_row.get("N", 0)) == 0:
        acc["prefix_wer_n_empty_ref"] += 1
    for k in ("S", "D", "I", "H", "N", "edits"):
        acc["prefix_wer_" + k] += int(hf_row.get(k, 0))


def _displayed_stability(tick_records: Sequence[dict], final_text: str, ref_word_count: int) -> dict:
    partials = [shangguan_tokens(tr["visible_text"]) for tr in tick_records]
    final_tokens = shangguan_tokens(final_text)
    trans = shangguan_transitions(partials, final_tokens)
    retracted = 0
    events = 0
    prev: Optional[list[str]] = None
    for seq in partials:
        if prev is not None:
            k = lcp_len(prev, seq)
            if k < len(prev):
                retracted += len(prev) - k
                events += 1
        prev = seq
    preview_display_words = sum(len(shangguan_tokens(tr["preview_text"])) for tr in tick_records)
    return {
        "unstable_words": int(trans["unstable_words"]),
        "unstable_segments": int(trans["unstable_segments"]),
        "final_words": int(trans["final_words"]),
        "retracted_words": int(retracted),
        "retraction_events": int(events),
        "displayed_preview_words": int(preview_display_words),
        "retraction_rate": round(retracted / preview_display_words, 6) if preview_display_words else None,
        "retraction_per_1000_ref_words": (round(1000.0 * retracted / ref_word_count, 6)
                                          if ref_word_count else None),
    }


def _raw_preview_stability(tick_records: Sequence[dict], final_text: str, ref_word_count: int) -> dict:
    partials = [shangguan_tokens(tr["obs_text"]) for tr in tick_records]
    final_tokens = shangguan_tokens(final_text)
    trans = shangguan_transitions(partials, final_tokens)
    retracted = 0
    events = 0
    prev: Optional[list[str]] = None
    for seq in partials:
        if prev is not None:
            k = lcp_len(prev, seq)
            if k < len(prev):
                retracted += len(prev) - k
                events += 1
        prev = seq
    displayed_partial_words = sum(len(seq) for seq in partials)
    return {
        "unstable_words": int(trans["unstable_words"]),
        "unstable_segments": int(trans["unstable_segments"]),
        "final_words": int(trans["final_words"]),
        "retracted_words": int(retracted),
        "retraction_events": int(events),
        "displayed_partial_words": int(displayed_partial_words),
        "retraction_rate": round(retracted / displayed_partial_words, 6) if displayed_partial_words else None,
        "retraction_per_1000_ref_words": (round(1000.0 * retracted / ref_word_count, 6)
                                          if ref_word_count else None),
    }


def tick_clock_diagnostic(ticks: Sequence[dict]) -> dict:
    """Sequential work-conserving tick-clock diagnostic (not word lag or coverage)."""
    c_prev = 0.0
    lateness: list[float] = []
    late_ticks = 0
    for tr in ticks:
        deadline = float(tr["now_s"])
        work = float(tr["pass_s"])
        a_k = max(deadline, c_prev)
        c_k = a_k + work
        if a_k > deadline + EPS:
            late_ticks += 1
        lateness.append(round(c_k - deadline, 6))
        c_prev = c_k
    return {
        "n_ticks": len(ticks),
        "finish_last_s": round(c_prev, 6) if ticks else None,
        "max_finish_lateness_s": round(max(lateness), 6) if lateness else None,
        "late_ticks": int(late_ticks),
        "finish_lateness_s": lateness,
        "is_word_lag": False,
        "gate_eligible": False,
        "note": "sequential tick-clock compute backlog from D_k=now_s, work_k=pass_s; not word lag/Cov",
    }


def evaluate_utterance(row: dict, replay: dict, oasr_scorer: OasrWerScorer,
                       raw_hf_scorer: RawHfWerScorer,
                       legacy_scorer: WhisperProxyLegacyScorer,
                       *, focus_mid_h_rights: Sequence[int] = (0, 2, 4, 6)) -> dict:
    """Compute per-utterance metrics (OASR primary; raw HF diagnostic; legacy separate)."""
    ref_text = str(row.get("ref") or "")
    final_text = str(row.get("final_text") or "")
    legacy_commit_text = str(row.get("commit_text") or "")
    ref_hf_tokens = ref_text.split()  # wer_default whitespace split; case/punctuation preserved
    ref_words_for_key = tokenize_words(ref_text)
    ref_key = [key for _raw, key in ref_words_for_key]
    ticks = replay["ticks"]
    n_ticks = len(ticks)
    dur_s = float(row["dur_s"])
    h_right = int(row["config"]["h_right"])
    committed_key = replay["committed_key"]
    committed_raw = replay["committed_raw"]
    eos = replay["eos"]
    final_committed_key = eos["final_committed_key"]
    final_committed_raw = eos["final_committed_raw"]
    final_committed_text = join_words(final_committed_raw)
    pre_eos_text = join_words(committed_raw)

    # ---- PRIMARY OASR, SECONDARY raw HF evaluate diagnostic, LEGACY Whisper-proxy ----
    oasr_scores = {
        "final_committed": oasr_scorer.score(ref_text, final_committed_text),
        "legacy_final_tick": oasr_scorer.score(ref_text, final_text),
        "legacy_commit_text": oasr_scorer.score(ref_text, legacy_commit_text),
    }
    raw_hf_scores = {
        "final_committed": raw_hf_scorer.score(ref_text, final_committed_text),
        "legacy_final_tick": raw_hf_scorer.score(ref_text, final_text),
        "legacy_commit_text": raw_hf_scorer.score(ref_text, legacy_commit_text),
    }
    legacy_scores = {
        "final_committed": legacy_scorer.score(ref_text, final_committed_text),
        "legacy_final_tick": legacy_scorer.score(ref_text, final_text),
        "legacy_commit_text": legacy_scorer.score(ref_text, legacy_commit_text),
    }

    # ---- ICE: requires frozen offline anchor; absent -> unavailable, never candidate final ----
    frozen_anchor = row.get("frozen_offline_text")
    if isinstance(frozen_anchor, str) and frozen_anchor.strip():
        offline_raw = [w for w, _k in tokenize_words(frozen_anchor)]
        ice_cost, ice_pairs = align_max_matches(committed_key, offline_raw)
        ice_wrong = len(committed_key) - len(ice_pairs)
        ice = {
            "available": True,
            "frozen_anchor_source": "row.frozen_offline_text",
            "wrong_committed_words": int(ice_wrong),
            "committed_words": int(len(committed_key)),
            "ice_percent": round(100.0 * ice_wrong / len(committed_key), 6) if committed_key else None,
            "reason": None,
        }
    else:
        ice = {
            "available": False,
            "frozen_anchor_source": None,
            "wrong_committed_words": None,
            "committed_words": int(len(committed_key)),
            "ice_percent": None,
            "reason": (
                "no frozen offline transcript anchor in source artifact (row.final_text is the "
                "candidate's own final tick decode, not independent/frozen offline text)"
            ),
        }
    # Separate diagnostic only: mismatch vs candidate's own final tick decode; NOT ICE.
    _self_cost, self_pairs = align_max_matches(committed_key, keys_of(final_text))
    self_wrong = len(committed_key) - len(self_pairs)
    candidate_self_mismatch = {
        "not_ice": True,
        "reason": ice["reason"],
        "wrong_committed_words_vs_candidate_final_text": int(self_wrong),
        "committed_words": int(len(committed_key)),
        "mismatch_percent": round(100.0 * self_wrong / len(committed_key), 6) if committed_key else None,
    }

    # ---- Mid-utterance ticks: 0 < prefix_end_s < duration; EOS/horizon ticks excluded ----
    mid_indices = [
        i for i in range(n_ticks - 1)
        if 0.0 < float(ticks[i]["prefix_end_s"]) < dur_s - 1e-6
    ]
    timeline, timeline_reason = extract_frozen_timeline(row, len(ref_hf_tokens))
    mid_acc = {name: _init_mid_variant_acc() for name in ("preview", "visible", "committed")}
    last_mid_pwer: Optional[dict] = None
    for i in mid_indices:
        tr = ticks[i]
        positions = int(tr["committed_after_len"])
        texts = {
            "preview": tr["obs_text"],
            "visible": tr["visible_text"],
            "committed": join_words(committed_raw[:positions]),
        }
        due = due_reference_count(timeline["word_ends_s"], float(tr["prefix_end_s"])) if timeline else None
        ref_prefix_text = join_words(ref_hf_tokens[:due]) if due is not None else None
        for variant, text in texts.items():
            acc = mid_acc[variant]
            hyp_tokens = str(text or "").split()
            min_edits = min_prefix_edit_distance(hyp_tokens, ref_hf_tokens)
            _acc_pwer_only(acc, min_edits)
            if timeline:
                oasr_prefix_row = oasr_scorer.score(ref_prefix_text, text)
                _acc_prefix_hf_counts(acc, oasr_prefix_row)
        if i == mid_indices[-1]:
            last_mid_pwer = {variant: int(min_prefix_edit_distance(text.split(), ref_hf_tokens))
                             for variant, text in texts.items()}
    if timeline and len(mid_indices) > 0:
        prefix_wer = {
            "available": True,
            "reason": None,
            "timeline_source": timeline["alignment_clock"],
            "metric": "OASR WER against frozen reference prefix due at prefix_end_s",
            "n_mid_ticks": len(mid_indices),
            "variants": {
                variant: {
                    **pool_oasr_count_rows([{
                        "S": acc["prefix_wer_S"], "D": acc["prefix_wer_D"], "I": acc["prefix_wer_I"],
                        "H": acc["prefix_wer_H"], "N": acc["prefix_wer_N"],
                        "edits": acc["prefix_wer_edits"],
                    }], scope_note=f"tick-pooled OASR prefix WER ({variant})"),
                    "n_rows": int(acc["prefix_wer_n_ticks"]),
                    "n_ticks": int(acc["prefix_wer_n_ticks"]),
                    "n_empty_ref": int(acc["prefix_wer_n_empty_ref"]),
                }
                for variant, acc in mid_acc.items()
            },
        }
    else:
        reason = timeline_reason or "no positive mid-utterance ticks (0 < prefix_end_s < duration)"
        prefix_wer = {
            "available": False,
            "reason": reason,
            "timeline_source": timeline["alignment_clock"] if timeline else None,
            "metric": None,
            "n_mid_ticks": len(mid_indices),
            "variants": {v: {"available": False, "pooled_wer": None, "pooled_wer_percent": None,
                             "reason": reason} for v in mid_acc},
        }
    pwer_nonfinal = {
        variant: {
            "n_ticks": int(acc["n_ticks"]),
            "sum_edits": int(acc["pwer_nonfinal_sum_edits"]),
            "mean_edits_per_tick": (round(acc["pwer_nonfinal_sum_edits"] / acc["n_ticks"], 6)
                                    if acc["n_ticks"] else None),
        }
        for variant, acc in mid_acc.items()
    }

    # ---- Stability (Shangguan exact) + retraction denominator displayed words ----
    displayed_stab = _displayed_stability(ticks, final_committed_text, len(ref_hf_tokens))
    raw_stab = _raw_preview_stability(ticks, final_text, len(ref_hf_tokens))
    tick_clock = tick_clock_diagnostic(ticks)

    return {
        "row_id": replay["row_id"],
        "config_id": replay["config_id"],
        "dataset": replay["dataset"],
        "key": replay["key"],
        "h_right": h_right,
        "w_cap_s": float(row["config"].get("w_cap_s", 0.0)),
        "hop_s": float(row["config"].get("hop_s", 0.0)),
        "la_k": int(replay["la_k"]),
        "holdback": int(replay["holdback"]),
        "in_step1_mid_hr_focus": bool(h_right in set(int(h) for h in focus_mid_h_rights)),
        "legacy_eos_conflict": bool(replay["legacy_eos_conflict"]),
        "replay_eos_conflict": bool(eos["eos_prefix_conflict"]),
        "replay_had_observation_conflict": bool(replay["stats"]["obs_conflict_ticks"] > 0),
        "n_ticks": int(n_ticks),
        "n_mid_ticks": int(len(mid_indices)),
        "committed_words": int(len(committed_key)),
        "eos_flushed_words": int(len(eos["flushed_key"])),
        "eos_skipped_prefix_words": int(eos["skipped_prefix_words"]),
        "eos_tail_start": int(eos["tail_start"]),
        "eos_alignment_cost": int(eos["alignment_cost"]),
        "eos_strict_prefix": bool(eos["eos_strict_prefix"]),
        "final_text_matches_last_tick_obs": bool(eos["final_text_matches_last_tick_obs"]),
        "obs_conflict_ticks": int(replay["stats"]["obs_conflict_ticks"]),
        "genuine_sub_conflict_ticks": int(replay["stats"]["genuine_sub_conflict_ticks"]),
        "truncation_conflict_ticks": int(replay["stats"]["truncation_conflict_ticks"]),
        "anchor_shift_count": int(row.get("anchor_shift_count", 0) or 0),
        "cap_blocked_count": int(row.get("cap_blocked_count", 0) or 0),
        "source_paced": bool(row.get("paced", False)),
        "ref": ref_text,
        "final_text": final_text,
        "legacy_commit_text": legacy_commit_text,
        "pre_eos_committed_text": pre_eos_text,
        "final_committed_text": final_committed_text,
        "visible_text_by_tick": [tr["visible_text"] for tr in ticks],
        "preview_text_by_tick": [tr["preview_text"] for tr in ticks],
        "visible_text_by_tick_source": "replay_proxy_derived_from_saved_observation_text",
        "stored_wave16_whisper_proxy": {
            "final_tick": row.get("final_wer"),
            "commit_text": row.get("commit_wer"),
        },
        "oasr_scores": oasr_scores,
        "raw_hf_scores": raw_hf_scores,
        "legacy_scores": legacy_scores,
        "ice": ice,
        "candidate_self_final_text_mismatch": candidate_self_mismatch,
        "prefix_wer": prefix_wer,
        "pwer_nonfinal": pwer_nonfinal,
        "pwer_last_mid": last_mid_pwer,
        "stability_displayed": displayed_stab,
        "stability_raw": raw_stab,
        "tick_clock": tick_clock,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _sum_oasr_group(records: Sequence[dict], field: str) -> dict:
    return pool_oasr_rows([r["oasr_scores"][field] for r in records], scope_note=f"{field} (OASR primary)")


def _sum_raw_hf_group(records: Sequence[dict], field: str) -> dict:
    return pool_raw_hf_rows([r["raw_hf_scores"][field] for r in records],
                            scope_note=f"{field} (raw HF evaluate diagnostic only)")


def _sum_legacy_group(records: Sequence[dict], field: str) -> dict:
    return pool_legacy_rows([r["legacy_scores"][field] for r in records], scope_note=f"{field} (legacy only)")


def _sum_prefix_wer(records: Sequence[dict]) -> dict:
    available = [r for r in records if r["prefix_wer"].get("available")]
    if not available:
        reasons: dict[str, int] = {}
        for r in records:
            reason = str(r["prefix_wer"].get("reason"))
            reasons[reason] = reasons.get(reason, 0) + 1
        return {
            "available": False,
            "pooled_wer": None,
            "pooled_wer_percent": None,
            "reason": next(iter(reasons), "no frozen candidate-independent reference timeline"),
            "reason_counts": reasons,
            "n_rows_with_timeline": 0,
            "variants": {v: {"available": False, "pooled_wer": None, "pooled_wer_percent": None}
                         for v in ("preview", "visible", "committed")},
            "note": (
                "prefix_wer is null without a frozen candidate-independent reference timeline; PWER is "
                "reported separately and is never substituted for prefix WER"
            ),
        }
    timelines: dict[str, int] = {}
    variants_out: dict[str, dict] = {}
    n_mid_ticks = 0
    for variant in ("preview", "visible", "committed"):
        counts = {"S": 0, "D": 0, "I": 0, "H": 0, "N": 0, "edits": 0}
        for r in available:
            v = r["prefix_wer"]["variants"][variant]
            if not v.get("available"):
                continue
            for k in counts:
                counts[k] += int(v.get(k, 0))
        n_ticks = sum(int(r["prefix_wer"]["variants"][variant].get("n_ticks", 0)) for r in available)
        n_empty = sum(int(r["prefix_wer"]["variants"][variant].get("n_empty_ref", 0)) for r in available)
        pooled = pool_oasr_count_rows([counts], scope_note=f"tick-pooled OASR prefix WER ({variant})")
        pooled["n_rows"] = n_ticks
        pooled["n_ticks"] = n_ticks
        pooled["n_empty_ref"] = n_empty
        variants_out[variant] = pooled
    for r in available:
        src = str(r["prefix_wer"].get("timeline_source"))
        timelines[src] = timelines.get(src, 0) + 1
        n_mid_ticks += int(r["prefix_wer"].get("n_mid_ticks", 0))
    return {
        "available": True,
        "reason": None,
        "n_rows_with_timeline": len(available),
        "n_mid_ticks": n_mid_ticks,
        "timeline_sources": timelines,
        "variants": variants_out,
        "note": "OASR WER against frozen reference prefix due at prefix_end_s (aggregated over tick rows)",
    }


def _sum_pwer(records: Sequence[dict]) -> dict:
    nonfinal: dict[str, dict] = {}
    for variant in ("preview", "visible", "committed"):
        n_ticks = sum(int(r["pwer_nonfinal"][variant]["n_ticks"]) for r in records)
        sum_edits = sum(int(r["pwer_nonfinal"][variant]["sum_edits"]) for r in records)
        final_edits = sum(int(r["raw_hf_scores"]["final_committed"]["edits"]) for r in records)
        final_words = sum(int(r["raw_hf_scores"]["final_committed"]["N"]) for r in records)
        nonfinal[variant] = {
            "n_ticks": n_ticks,
            "sum_edits": sum_edits,
            "mean_edits_per_tick": round(sum_edits / n_ticks, 6) if n_ticks else None,
            "final_partial_edits_full_ref": final_edits,
            "final_partial_ref_words": final_words,
            "total_sum_edits": sum_edits + final_edits,
            "total_n_partials": n_ticks + len(records),
            "mean_edits_per_partial": (round((sum_edits + final_edits) / (n_ticks + len(records)), 6)
                                       if (n_ticks + len(records)) else None),
        }
    return {
        "metric": "PWER",
        "is_wer": False,
        "not_comparable_to_final_wer": True,
        "definition": (
            "Bruguier PWER: non-final mid partials use min word-edit distance over reference prefixes; "
            "final hypothesis uses ordinary full-reference alignment; summed errors, never called WER"
        ),
        "tokenization": "raw whitespace tokens (wer_default split; case/punctuation preserved)",
        "non_final_mid_ticks_by_variant": nonfinal,
    }


def _sum_stability(records: Sequence[dict], field: str) -> dict:
    unstable_words = sum(int(r[field]["unstable_words"]) for r in records)
    unstable_segments = sum(int(r[field]["unstable_segments"]) for r in records)
    final_words = sum(int(r[field]["final_words"]) for r in records)
    retracted = sum(int(r[field]["retracted_words"]) for r in records)
    events = sum(int(r[field]["retraction_events"]) for r in records)
    denom_key = "displayed_preview_words" if field == "stability_displayed" else "displayed_partial_words"
    denom = sum(int(r[field][denom_key]) for r in records)
    n = len(records)
    return {
        "unstable_words": unstable_words,
        "unstable_segments": unstable_segments,
        "final_words": final_words,
        "upwr": round(unstable_words / final_words, 6) if final_words else None,
        "upsr": round(unstable_segments / n, 6) if n else None,
        "retracted_words": retracted,
        "retraction_events": events,
        "displayed_words": denom,
        "retraction_rate": round(retracted / denom, 6) if denom else None,
        "retraction_per_1000_ref_words": (
            round(1000.0 * retracted / sum(len(r["ref"].split()) for r in records), 6)
            if sum(len(r["ref"].split()) for r in records) else None
        ),
        "n_utterances": n,
        "upwr_upsr_source": "Shangguan et al., Interspeech 2020 (unclipped; ranges [0, inf))",
    }


def _sum_lag_and_coverage(records: Sequence[dict]) -> dict:
    n = len(records)
    lateness: list[float] = []
    late_ticks = 0
    total_ticks = 0
    max_finish = 0.0
    for r in records:
        tc = r["tick_clock"]
        lateness.extend(tc.get("finish_lateness_s", []))
        late_ticks += int(tc["late_ticks"])
        total_ticks += int(tc["n_ticks"])
        if tc.get("max_finish_lateness_s") is not None:
            max_finish = max(max_finish, float(tc["max_finish_lateness_s"]))
    return {
        "paced": False,
        "gate_eligible": False,
        "acoustic_commit_lag": {
            "available": False, "p50_s": None, "p95_s": None, "max_s": None,
            "reason": (
                "Exp 1.1 source is unpaced and replay has no wall clock or independent forced-alignment "
                "word ends; commit events may be fragmented. Acoustic/paced lag is unavailable."
            ),
        },
        "cov_0_56_s": {
            "available": False, "percent": None, "covered_words": None, "denominator_words": None,
            "reason": (
                "Realtime Cov(0.56 s) requires paced execution and independent acoustic/frozen word clocks; "
                "neither exists in this unpaced replay artifact. Never-committed denominator cannot be "
                "reconstructed from valid word clocks, so Cov is null and gate_eligible=false."
            ),
        },
        "model_clock_lag": {
            "available": False, "p50_s": None, "p95_s": None, "max_s": None,
            "reason": (
                "Valid frozen word-end clocks / non-fragmented commit-event word timestamps are absent "
                "(ticks store only tick-level now_s/pass_s; interim/commit events are fragmented); no "
                "word-level model-clock lag is emitted."
            ),
            "gate_eligible": False,
        },
        "tick_clock_diagnostic": {
            "is_word_lag": False,
            "gate_eligible": False,
            "n_rows": n,
            "n_ticks": total_ticks,
            "late_ticks": late_ticks,
            "late_tick_fraction": round(late_ticks / total_ticks, 6) if total_ticks else None,
            "finish_lateness_relative_to_deadline_s": lag_stats(lateness),
            "max_row_finish_lateness_s": round(max_finish, 6) if records else None,
            "note": (
                "Sequential work-conserving tick clock A_k=max(D_k,C_{k-1}), C_k=A_k+pass_s with "
                "D_k=tick.now_s; diagnostic of tick compute backlog only, NOT word lag or coverage."
            ),
        },
        "commit_event_fragmentation": {
            "source_event_fields": ["word", "end_s", "wall_s", "lag_s"],
            "fragmented_word_fragments_possible": True,
            "used_for_timing": False,
            "note": "wave16 commit_events can split words at token-LCP boundaries; not used for clocks",
        },
    }


def summarize_records(records: Sequence[dict]) -> dict:
    records = list(records)
    n = len(records)
    oasr_primary = {
        "role": "PRIMARY_GATE_AND_REBASELINE",
        "final_committed_wer": _sum_oasr_group(records, "final_committed"),
        "legacy_final_tick_rescored_oasr": _sum_oasr_group(records, "legacy_final_tick"),
        "legacy_commit_text_rescored_oasr": _sum_oasr_group(records, "legacy_commit_text"),
    }
    raw_hf_secondary = {
        "role": "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE",
        "final_committed_wer": _sum_raw_hf_group(records, "final_committed"),
        "legacy_final_tick_rescored_raw_hf": _sum_raw_hf_group(records, "legacy_final_tick"),
        "legacy_commit_text_rescored_raw_hf": _sum_raw_hf_group(records, "legacy_commit_text"),
        "note": (
            "Raw Hugging Face evaluate/jiwer WER (case/punctuation preserved). Diagnostic only; never "
            "used for gates, unlock threshold, rebaseline or deltas."
        ),
    }
    legacy = {
        "role": "LEGACY_ONLY_NOT_PRIMARY",
        "final_committed_wer": _sum_legacy_group(records, "final_committed"),
        "legacy_final_tick_wer": _sum_legacy_group(records, "legacy_final_tick"),
        "legacy_commit_text_wer": _sum_legacy_group(records, "legacy_commit_text"),
        "stored_wave16_whisper_proxy": _pool_stored_wave16(records),
    }
    oasr_final = oasr_primary["final_committed_wer"].get("pooled_wer_percent")
    oasr_leg_commit = oasr_primary["legacy_commit_text_rescored_oasr"].get("pooled_wer_percent")
    oasr_leg_final = oasr_primary["legacy_final_tick_rescored_oasr"].get("pooled_wer_percent")
    raw_hf_final = raw_hf_secondary["final_committed_wer"].get("pooled_wer_percent")
    leg_final = legacy["final_committed_wer"].get("wer_percent")
    rebaseline = {
        "primary_metric": ec.OASR_SCORER_NAME,
        "primary_metric_family": "OASR (official EnglishTextNormalizer + kaldialign merge_compounds=True)",
        "oasr_final_committed_wer_percent": oasr_final,
        "oasr_legacy_commit_text_wer_percent": oasr_leg_commit,
        "oasr_legacy_final_tick_wer_percent": oasr_leg_final,
        "oasr_delta_replay_minus_legacy_commit_text_pp": (
            round(oasr_final - oasr_leg_commit, 6)
            if oasr_final is not None and oasr_leg_commit is not None else None
        ),
        "oasr_delta_replay_minus_legacy_final_tick_pp": (
            round(oasr_final - oasr_leg_final, 6)
            if oasr_final is not None and oasr_leg_final is not None else None
        ),
        "unlock_threshold": {
            "value_percent": LEGACY_UNLOCK_THRESHOLD_PERCENT,
            "metric": ec.OASR_SCORER_NAME,
            "redeclared_oasr": True,
            "applies_to": "primary_oasr.final_committed_wer.pooled_wer_percent",
            "meets_oasr_4_5": (bool(oasr_final <= LEGACY_UNLOCK_THRESHOLD_PERCENT)
                               if oasr_final is not None else None),
            "raw_hf_or_legacy_applies": False,
            "note": (
                "Wave-17 <=4.5% Step-1 replay unlock is redeclared under official OASR WER, not raw HF "
                "evaluate and not legacy Whisper-proxy. U24/U24H14/sibling anchors must be rescored "
                "OASR-on-OASR from raw texts for Pareto comparison."
            ),
        },
        "raw_hf_evaluate_diagnostic": {
            "role": "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE",
            "raw_hf_final_committed_wer_percent": raw_hf_final,
            "note": "Not used for gates, unlock, rebaseline or deltas.",
        },
        "legacy_whisper_proxy_traceability": {
            "role": "LEGACY_ONLY_NOT_PRIMARY",
            "final_committed_wer_percent": leg_final,
            "note": "Legacy Whisper-proxy is not the unlock metric and is never mixed with OASR deltas.",
        },
    }
    ice_avail = [r for r in records if r["ice"].get("available")]
    ice_summary = {
        "available": bool(ice_avail) and len(ice_avail) == len(records) and n > 0,
        "frozen_offline_anchor": bool(ice_avail) and len(ice_avail) == len(records) and n > 0,
        "wrong_committed_words": (sum(int(r["ice"]["wrong_committed_words"]) for r in ice_avail)
                                  if ice_avail and len(ice_avail) == len(records) else None),
        "committed_words": sum(int(r["committed_words"]) for r in records),
        "ice_percent": None,
        "reason": None if (ice_avail and len(ice_avail) == len(records) and n) else (
            "no frozen offline transcript anchor in source artifact; row.final_text is candidate's own "
            "final tick decode, not an independent/frozen offline anchor; ICE unavailable"
        ),
    }
    if ice_summary["available"] and ice_summary["committed_words"]:
        ice_summary["ice_percent"] = round(
            100.0 * ice_summary["wrong_committed_words"] / ice_summary["committed_words"], 6
        )
    self_mismatch_wrong = sum(int(r["candidate_self_final_text_mismatch"]["wrong_committed_words_vs_candidate_final_text"])
                              for r in records)
    committed_total = sum(int(r["committed_words"]) for r in records)
    candidate_self = {
        "not_ice": True,
        "label": "candidate_self_final_text_mismatch_diagnostic",
        "wrong_committed_words": self_mismatch_wrong,
        "committed_words": committed_total,
        "mismatch_percent": round(100.0 * self_mismatch_wrong / committed_total, 6) if committed_total else None,
        "note": "Diagnostic only against the candidate's own final tick decode; this is NOT irreversible commit error.",
    }
    datasets: dict[str, int] = {}
    h_rights: dict[str, int] = {}
    for r in records:
        datasets[str(r["dataset"])] = datasets.get(str(r["dataset"]), 0) + 1
        h_rights[str(r["h_right"])] = h_rights.get(str(r["h_right"]), 0) + 1
    return {
        "scope": {
            "n_rows": n,
            "n_utterances": len({(str(r["dataset"]), str(r["key"])) for r in records}),
            "n_configs": len({str(r["config_id"]) for r in records}),
            "h_rights": sorted(int(h) for h in {int(r["h_right"]) for r in records}),
            "rows_by_h_right": dict(sorted(h_rights.items(), key=lambda kv: int(kv[0]))),
            "rows_by_dataset": dict(sorted(datasets.items())),
        },
        "scoring": {
            "primary_oasr": oasr_primary,
            "raw_hf_evaluate": raw_hf_secondary,
            "legacy_whisper_proxy": legacy,
            "rebaseline": rebaseline,
        },
        "final_committed": {
            "oasr_wer_primary": oasr_primary["final_committed_wer"],
            "raw_hf_evaluate_diagnostic": raw_hf_secondary["final_committed_wer"],
            "legacy_whisper_proxy_wer": legacy["final_committed_wer"],
            "note": (
                "Full reference; all uncommitted/deleted words count as errors. OASR WER is primary for "
                "gates/rebaseline/deltas; raw HF evaluate is secondary diagnostic; legacy Whisper separate."
            ),
        },
        "irreversible_commit_error": ice_summary,
        "candidate_self_final_text_mismatch_diagnostic": candidate_self,
        "mid_utterance": {
            "mid_tick_definition": "non-final ticks with 0 < prefix_end_s < duration (cutoff prefix_end_s)",
            "prefix_wer": _sum_prefix_wer(records),
            "pwer": _sum_pwer(records),
        },
        "lag_and_coverage": _sum_lag_and_coverage(records),
        "stability": {
            "displayed_policy_proxy": _sum_stability(records, "stability_displayed"),
            "raw_observation_preview_proxy": _sum_stability(records, "stability_raw"),
            "note": "Shangguan et al. 2020 exact UPWR/UPSR (Table-1 self-test in diagnostics); values unclipped [0, inf)",
        },
        "tick_anomalies": {
            "observation_conflict_ticks": sum(int(r["obs_conflict_ticks"]) for r in records),
            "genuine_substitution_conflict_ticks": sum(int(r["genuine_sub_conflict_ticks"]) for r in records),
            "truncation_conflict_ticks": sum(int(r["truncation_conflict_ticks"]) for r in records),
            "rows_with_observation_conflict": sum(1 for r in records if r["obs_conflict_ticks"] > 0),
            "rows_with_anchor_shift": sum(1 for r in records if r["anchor_shift_count"] > 0),
            "rows_with_cap_blocked": sum(1 for r in records if r["cap_blocked_count"] > 0),
            "rows_eos_flushed_tail": sum(1 for r in records if r["eos_flushed_words"] > 0),
            "eos_flushed_words": sum(int(r["eos_flushed_words"]) for r in records),
            "eos_skipped_prefix_words": sum(int(r["eos_skipped_prefix_words"]) for r in records),
            "rows_with_skipped_prefix_words": sum(1 for r in records if r["eos_skipped_prefix_words"] > 0),
            "rows_source_paced": sum(1 for r in records if r["source_paced"]),
            "legacy_eos_conflict_rows": sum(1 for r in records if r["legacy_eos_conflict"]),
            "replay_eos_conflict_rows": sum(1 for r in records if r["replay_eos_conflict"]),
        },
    }


def compact_utterance(rec: dict) -> dict:
    """JSON-sized per-row summary; persists raw texts and replay visible/preview texts per tick."""
    keys = [
        "row_id", "config_id", "dataset", "key", "h_right", "w_cap_s", "hop_s", "la_k", "holdback",
        "in_step1_mid_hr_focus", "legacy_eos_conflict", "replay_eos_conflict",
        "replay_had_observation_conflict", "n_ticks", "n_mid_ticks", "committed_words",
        "eos_flushed_words", "eos_skipped_prefix_words", "eos_tail_start", "eos_alignment_cost",
        "eos_strict_prefix", "final_text_matches_last_tick_obs", "obs_conflict_ticks",
        "genuine_sub_conflict_ticks", "truncation_conflict_ticks", "anchor_shift_count",
        "cap_blocked_count", "source_paced", "ref", "final_text", "legacy_commit_text",
        "pre_eos_committed_text", "final_committed_text", "visible_text_by_tick",
        "preview_text_by_tick", "visible_text_by_tick_source", "stored_wave16_whisper_proxy",
        "oasr_scores", "raw_hf_scores", "legacy_scores", "ice", "candidate_self_final_text_mismatch",
        "prefix_wer", "pwer_nonfinal", "pwer_last_mid", "stability_displayed", "stability_raw",
    ]
    out = {k: rec[k] for k in keys}
    tc = rec["tick_clock"]
    out["tick_clock_diagnostic"] = {
        "n_ticks": tc["n_ticks"], "finish_last_s": tc["finish_last_s"],
        "max_finish_lateness_s": tc["max_finish_lateness_s"], "late_ticks": tc["late_ticks"],
        "is_word_lag": False, "gate_eligible": False,
    }
    return out


# ---------------------------------------------------------------------------
# Input loading, CLI, and result assembly
# ---------------------------------------------------------------------------
def _resolve(value: Optional[str]) -> Optional[Path]:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _csv_ints(text: str) -> list[int]:
    out = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not out:
        raise ValueError("comma-separated integer list cannot be empty")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", "--in-json", dest="input", default=DEFAULT_INPUT,
                    help=f"Exp 1.1 result JSON (default: {DEFAULT_INPUT})")
    ap.add_argument("--output", "--out-json", dest="output", default=DEFAULT_OUTPUT,
                    help=f"replay result JSON (default: {DEFAULT_OUTPUT})")
    ap.add_argument("--mid-h-rights", default=DEFAULT_MID_H_RIGHTS,
                    help="h_right values for the Step-1 true mid-utterance focus subset")
    ap.add_argument("--limit", type=int, default=0,
                    help="optional max rows per config_id for smoke runs (0 = all)")
    return ap.parse_args(argv)


def load_input(path: Path) -> tuple[dict, list[dict], str]:
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    _require(isinstance(doc, dict), "input JSON root must be an object")
    rows = doc.get("utterances")
    _require(isinstance(rows, list) and len(rows) > 0, "input JSON must contain non-empty 'utterances'")
    for idx, row in enumerate(rows):
        validate_row(row, idx)
    return doc, rows, sha256


def _select_rows(rows: Sequence[dict], limit: int) -> list[dict]:
    if limit <= 0:
        return list(rows)
    seen: dict[str, int] = defaultdict(int)
    out: list[dict] = []
    for row in rows:
        cid = str(row["config_id"])
        if seen[cid] < limit:
            seen[cid] += 1
            out.append(row)
    return out


def _pool_stored_wave16(records: Sequence[dict]) -> dict:
    def _pool(field: str) -> dict:
        edits = words = penalty = 0
        for r in records:
            item = (r.get("stored_wave16_whisper_proxy") or {}).get(field) or {}
            edits += int(item.get("edits", 0) or 0)
            words += int(item.get("words", 0) or 0)
            penalty += int(item.get("penalty", 0) or 0)
        return {
            "edits": edits, "words": words, "penalty": penalty,
            "wer_percent": round(100.0 * edits / words, 6) if words else None,
        }
    return {
        "role": "STORED_WAVE16_WHISPER_PROXY_NOT_HF",
        "final_tick_wer": _pool("final_tick"),
        "commit_text_wer": _pool("commit_text"),
    }


def _oasr_crosscheck(records: Sequence[dict]) -> dict:
    refs = [str(r["ref"]) for r in records]
    hyps = [str(r["final_committed_text"]) for r in records]
    out = ec.oasr_wer(refs, hyps, crosscheck=True)
    return {
        "pooled_wer_percent": out.get("pooled_wer_percent"),
        "align_manifests_crosscheck": out.get("align_manifests_crosscheck"),
    }


def _conflict_breakdown(recs: Sequence[dict], flag: str) -> dict:
    return {
        "no_conflict": summarize_records([r for r in recs if not r[flag]]),
        "conflict": summarize_records([r for r in recs if r[flag]]),
    }


def build_result(input_path: Path, args) -> dict:
    started = time.time()
    source_doc, all_rows, input_sha = load_input(input_path)
    rows = _select_rows(all_rows, int(args.limit))
    focus_h = _csv_ints(args.mid_h_rights)
    oasr_scorer, raw_hf_scorer, legacy_scorer = build_scorers()

    records: list[dict] = []
    for index, row in enumerate(rows):
        replay = replay_row(row)
        records.append(evaluate_utterance(
            row, replay, oasr_scorer, raw_hf_scorer, legacy_scorer, focus_mid_h_rights=focus_h
        ))
        if (index + 1) % 200 == 0 or index + 1 == len(rows):
            print(f"[wave17-step1] replayed {index + 1}/{len(rows)} rows", flush=True)

    config_order: list[str] = []
    config_meta: dict[str, dict] = {}
    for row in rows:
        cid = str(row["config_id"])
        if cid not in config_meta:
            config_order.append(cid)
            cfg = row["config"]
            config_meta[cid] = {
                "config_id": cid,
                "w_cap_s": float(cfg.get("w_cap_s", 0.0)),
                "hop_s": float(cfg.get("hop_s", 0.0)),
                "h_right": int(cfg.get("h_right", -1)),
                "la_k": int(cfg.get("la_k", DEFAULT_LA_K)),
                "holdback": int(cfg.get("holdback", DEFAULT_HOLDBACK)),
                "in_step1_mid_hr_focus": bool(int(cfg.get("h_right", -1)) in set(focus_h)),
            }

    focus_records = [r for r in records if r["in_step1_mid_hr_focus"]]
    focus_summary = summarize_records(focus_records)
    all_summary = summarize_records(records)
    by_config: dict[str, dict] = {}
    for cid in config_order:
        summary = summarize_records([r for r in records if r["config_id"] == cid])
        summary["config"] = config_meta[cid]
        by_config[cid] = summary

    datasets_all = sorted({str(r["dataset"]) for r in records})
    by_dataset = {
        "step1_mid_hr_subset": {
            ds: summarize_records([r for r in focus_records if r["dataset"] == ds])
            for ds in sorted({str(r["dataset"]) for r in focus_records})
        },
        "all_configs": {
            ds: summarize_records([r for r in records if r["dataset"] == ds]) for ds in datasets_all
        },
    }

    n_source_rows = len(all_rows)
    n_source_paced = sum(1 for r in all_rows if bool(r.get("paced", False)))
    n_source_lag_present = sum(
        1 for r in all_rows for e in (r.get("interim_events") or []) + (r.get("commit_events") or [])
        if e.get("lag_s") is not None
    )
    table1 = shangguan_table1_selftest()
    _require(bool(table1["ok"]), f"Shangguan Table-1 self-test failed: {table1}")
    mid_prefix_summary = all_summary["mid_utterance"]["prefix_wer"]
    mid_prefix_available = bool(mid_prefix_summary.get("available"))
    mid_prefix_value = (
        mid_prefix_summary.get("variants", {}).get("preview", {}).get("pooled_wer_percent")
        if mid_prefix_available else None
    )

    result = {
        "experiment_id": EXPERIMENT_ID,
        "track": "Wave-17 Step 1",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "input": {
            "path": str(input_path),
            "sha256": input_sha,
            "experiment_id": source_doc.get("experiment_id"),
            "measurement_label": source_doc.get("measurement_label"),
            "git_sha": source_doc.get("git_sha"),
            "n_rows": n_source_rows,
            "n_rows_replayed": len(rows),
            "limit_per_config": int(args.limit),
            "configurations": list(config_order),
        },
        "measurement_label": "MEASURED_REPLAY_ZERO_ORT",
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "onnxruntime_used": False,
            "onnxruntime_imported": any("onnxruntime" in k for k in sys.modules),
            "heavy_lock_used": False,
            "wall_s": round(time.time() - started, 4),
        },
        "reproducibility": {
            "deterministic": True,
            "fitted_parameters": [],
            "n_fitted_parameters": 0,
            "replay_parameters_from_input": {
                "la_k": "row.config.la_k (default 2)",
                "holdback": "row.config.holdback (default 0)",
            },
        },
        "scorers": {
            "primary_oasr": oasr_scorer.metadata(),
            "secondary_raw_hf_evaluate": raw_hf_scorer.metadata(),
            "legacy_whisper_proxy": legacy_scorer.metadata(),
            "separation": (
                "Official OASR WER is PRIMARY for all gates, 4.5% unlock, rebaseline and deltas. Raw HF "
                "evaluate/jiwer WER is retained only under raw_hf_evaluate diagnostics and is never used "
                "for gate/rebaseline/delta fields. Legacy Whisper-proxy is separate and not the unlock "
                "metric. Punctuation/case reconciliation is used ONLY for commit matching, never scoring."
            ),
        },
        "evidence": {
            "primary_scorer": {
                "name": ec.OASR_SCORER_NAME,
                "role": "PRIMARY_GATE_AND_REBASELINE",
                "normalizer_revision": ec.OASR_NORMALIZER_REVISION,
            },
            "secondary_raw_hf_evaluate": {
                "name": "raw_hf_evaluate",
                "underlying_scorer": ec.SCORER_NAME,
                "role": "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE",
            },
            "unlock_threshold_metric": {
                "value_percent": LEGACY_UNLOCK_THRESHOLD_PERCENT,
                "metric": ec.OASR_SCORER_NAME,
                "redeclared_oasr": True,
                "raw_hf_or_legacy_applies": False,
            },
            "pacing": {
                "source_rows_paced": n_source_paced,
                "source_rows_total": n_source_rows,
                "source_non_null_event_lag_s": n_source_lag_present,
                "replay_paced": False,
            },
            "acoustic_commit_lag": {"status": "UNAVAILABLE", "gate_eligible": False,
                                    "value": None, "reason": "source unpaced; no forced-alignment word ends"},
            "cov_0_56_s": {"status": "UNAVAILABLE", "gate_eligible": False,
                           "value": None, "percent": None, "reason": "unpaced replay; no valid word clocks"},
            "model_clock_lag": {
                "status": "UNAVAILABLE_NO_VALID_WORD_CLOCKS",
                "gate_eligible": False,
                "value": None,
                "reason": (
                    "Ticks lack token/word timestamps and commit events can be fragmented; no frozen "
                    "word-end clock exists. Only tick-clock compute-backlog diagnostic is emitted, not lag."
                ),
            },
            "mid_utterance_reference_timeline": {
                "available": mid_prefix_available,
                "reason": mid_prefix_summary.get("reason"),
                "prefix_wer": mid_prefix_value,
                "pwer_separately_labeled": True,
                "cutoff_field": "prefix_end_s",
                "mid_tick_condition": "non-final tick with 0 < prefix_end_s < duration",
                "never_choose_best_prefix_as_wer": True,
            },
            "irreversible_commit_error": {
                "available": bool(all_summary["irreversible_commit_error"]["available"]),
                "frozen_offline_anchor": bool(all_summary["irreversible_commit_error"]["frozen_offline_anchor"]),
                "value": all_summary["irreversible_commit_error"].get("ice_percent"),
                "reason": all_summary["irreversible_commit_error"].get("reason"),
            },
            "displayed_snapshot": {
                "source_observation_text_is_actual_la_display": False,
                "source_observation_text_labeled_observation_proxy": True,
                "replay_visible_text_persisted_per_tick": True,
                "replay_visible_text_label": "replay_proxy_derived_from_saved_observation_text",
                "note": (
                    "Saved ticks contain observation_text/active_text, not verified historical LA display; "
                    "replay-derived visible/preview texts are persisted per tick and labeled proxy."
                ),
            },
        },
        "method": {
            "word_key": (
                "casefold + strip leading/trailing Unicode non-word chars for commit reconciliation only; "
                "internal apostrophes/hyphens kept; punctuation-only tokens skipped; substitutions never equal"
            ),
            "commit_rule": (
                "word-level LocalAgreement-k over tick observation_text: commit LCP of last k observations minus "
                "holdback when it extends append-only committed words and current observation starts with them"
            ),
            "preview_rule": (
                "if current observation keys start with committed keys, preview = remaining observation words; "
                "otherwise preview = [] (unalignable) and the tick counts as a conflict"
            ),
            "eos_flush_rule": (
                "align pre-EOS committed words to final tick observation words (min edits then max exact matches); "
                "reconcile punctuation/case of matched committed words from final observation; append final tail "
                "after the last exact match (tail_start = last matched final index + 1, or 0 if no match). "
                "Committed words are never revised/removed; final words skipped inside committed prefix are not inserted"
            ),
            "oasr_primary": (
                "Official OASR WER (EnglishTextNormalizer + kaldialign merge_compounds=True, pooled micro) "
                "is PRIMARY for final committed WER, gates, 4.5% unlock, rebaseline and deltas; full reference"
            ),
            "raw_hf_evaluate_secondary": (
                "Raw HF evaluate/jiwer wer_default WER (case/punctuation preserved) retained only under "
                "raw_hf_evaluate diagnostics; never used for gates, unlock, rebaseline or deltas"
            ),
            "legacy_whisper_proxy": "exp1a.wer_counts with Whisper EnglishTextNormalizer; separate legacy table only",
            "prefix_wer": (
                "Requires a frozen candidate-independent reference word-end timeline; reference prefix = words with "
                "frozen end_s <= tick.prefix_end_s. Absent timeline -> prefix_wer=null+reason (no per-hypothesis best prefix)"
            ),
            "pwer": (
                "Bruguier PWER: non-final mid partials use min word-edit distance over reference prefixes; final "
                "hypothesis uses full-reference alignment; summed errors; never called WER or compared to final WER"
            ),
            "upwr_upsr": (
                "Shangguan et al. 2020 exact: revised segment when previous segment not prefix of current; unstable "
                "words = len(prev)-lcp(prev,current); UPWR=total unstable words/total final-hypothesis words; "
                "UPSR=unstable segments/total utterances; ranges [0,inf), unclipped; final hypothesis included"
            ),
            "retraction_rate": "retracted preview word tokens / displayed preview word tokens (legacy per-1000-ref is separate)",
            "ice": "requires frozen offline anchor; absent -> unavailable/null; candidate final text never substituted",
            "lag": "unpaced replay: acoustic lag, Cov(0.56 s), and word-level model-clock lag are null+reason, gate_eligible=false",
        },
        "accuracy": {
            "step1_mid_hr_subset": focus_summary,
            "all_configs": all_summary,
        },
        "rebaseline": {
            "step1_mid_hr_subset": focus_summary["scoring"]["rebaseline"],
            "all_configs": all_summary["scoring"]["rebaseline"],
        },
        "by_config": by_config,
        "by_legacy_eos_conflict": {
            "all_configs": _conflict_breakdown(records, "legacy_eos_conflict"),
            "step1_mid_hr_subset": _conflict_breakdown(focus_records, "legacy_eos_conflict"),
        },
        "by_replay_conflict": {
            "eos_prefix_conflict": {
                "all_configs": _conflict_breakdown(records, "replay_eos_conflict"),
                "step1_mid_hr_subset": _conflict_breakdown(focus_records, "replay_eos_conflict"),
            },
            "observation_conflict": {
                "all_configs": _conflict_breakdown(records, "replay_had_observation_conflict"),
                "step1_mid_hr_subset": _conflict_breakdown(focus_records, "replay_had_observation_conflict"),
            },
        },
        "by_dataset": by_dataset,
        "diagnostics": {
            "source_tick_schema": sorted({k for r in rows for t in r["ticks"] for k in t}),
            "source_row_keys": sorted({k for r in rows for k in r}),
            "tick_text_fields_only": True,
            "token_ids_or_pieces_in_ticks": False,
            "tick_level_replay_limitation": (
                "Saved ticks store rendered observation_text/active_text and counts only (no token ids/pieces/"
                "timestamps). Replay operates on rendered observation words; wave16 carry stitching artifacts "
                "(duplicate boundary words, empty active decodes) remain in the observation stream and are "
                "counted as conflicts rather than silently repaired. Replay visible/preview text is a proxy "
                "persisted per tick, not verified original LA display."
            ),
            "oasr_manifest_crosscheck": {
                scope: {
                    "pooled_wer_percent": oasr_cross["pooled_wer_percent"],
                    "align_manifests_crosscheck": oasr_cross.get("align_manifests_crosscheck"),
                    "matches_summary": bool(
                        oasr_cross["pooled_wer_percent"]
                        == summary["scoring"]["primary_oasr"]["final_committed_wer"]["pooled_wer_percent"]
                    ),
                }
                for scope, oasr_cross, summary in (
                    ("step1_mid_hr_subset",
                     _oasr_crosscheck(focus_records), focus_summary),
                    ("all_configs", _oasr_crosscheck(records), all_summary),
                )
            },
            "shangguan_table1_selftest": table1,
            "placeholder_checks": {
                "all_last_tick_obs_equal_final_text": sum(
                    1 for r in rows
                    if str(r["ticks"][-1].get("observation_text", "")) == str(r.get("final_text") or "")
                ),
                "n_rows_checked": len(rows),
            },
            "notes": (
                "Step 1 zero-ORT diagnostic replay of unpaced Exp 1.1 ticks. Official OASR WER is PRIMARY "
                "for all gate/rebaseline/delta fields and the 4.5% unlock; raw HF evaluate is secondary "
                "diagnostic only; legacy Whisper-proxy is separate. No fitted parameters; no gate-eligible "
                "acoustic lag/Cov; ICE/prefix WER unavailable without frozen anchors/timeline."
            ),
        },
        "utterances": [compact_utterance(r) for r in records],
    }
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path = _resolve(args.input)
    output_path = _resolve(args.output)
    try:
        if args.limit < 0:
            raise ValueError("--limit must be >= 0")
        if input_path is None or not input_path.exists():
            raise FileNotFoundError(f"input JSON not found: {input_path}")
        if output_path is None:
            raise ValueError("--output is required")
        result = build_result(input_path, args)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
    except (ValueError, KeyError, OSError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"[wave17-step1] error: {exc}", file=sys.stderr)
        return 1
    focus = result["accuracy"]["step1_mid_hr_subset"]
    print(
        f"[wave17-step1] wrote {output_path} rows={len(result['utterances'])} "
        f"focus_rows={focus['scope']['n_rows']} "
        f"oasr_final_commit={focus['scoring']['primary_oasr']['final_committed_wer']['pooled_wer_percent']} "
        f"raw_hf_eval={focus['scoring']['raw_hf_evaluate']['final_committed_wer']['pooled_wer_percent']} "
        f"legacy_whisper_final_commit="
        f"{focus['scoring']['legacy_whisper_proxy']['final_committed_wer']['wer_percent']} "
        f"prefix_wer={focus['mid_utterance']['prefix_wer']['pooled_wer_percent']} "
        f"pwer_nonfinal_mean={focus['mid_utterance']['pwer']['non_final_mid_ticks_by_variant']['preview']['mean_edits_per_tick']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
