"""Wave-17 evaluation contract: Hugging-Face-compatible WER and explicit metric units.

Primary sources:
- https://github.com/huggingface/evaluate/blob/main/metrics/wer/wer.py
- https://github.com/huggingface/evaluate/blob/main/metrics/wer/README.md
- https://github.com/jitsi/jiwer

HF's WER metric uses jiwer's default word transform and unit-cost word Levenshtein
alignment, then pools insertions/deletions/substitutions over utterances. It does NOT
apply Whisper normalization, lowercasing, punctuation removal, or compound merging.
This module calls ``jiwer.process_words`` directly because jiwer 4.0 removed the old
``compute_measures`` API used by some ``evaluate`` versions.
"""
from __future__ import annotations

from importlib.metadata import version as package_version
from pathlib import Path
from typing import Iterable, Sequence
import sys

import jiwer


ROOT = Path(__file__).resolve().parents[1]
_NORMALIZER_ROOT = ROOT / "experiments" / "whisper_normalizer"
if str(_NORMALIZER_ROOT) not in sys.path:
    sys.path.insert(0, str(_NORMALIZER_ROOT))


SCORER_NAME = "hf_wer"
TRANSFORM_NAME = "wer_default"


def hf_wer_per_utterance(reference: str, hypothesis: str) -> dict:
    """Return HF/jiwer counts for one raw reference/hypothesis pair.

    ``wer_default`` only strips/collapses whitespace and splits words. Case and
    punctuation are deliberately preserved. Empty-reference insertions are retained
    in the counts, matching HF aggregation semantics.
    """
    measures = jiwer.process_words(
        reference,
        hypothesis,
        reference_transform=jiwer.wer_default,
        hypothesis_transform=jiwer.wer_default,
    )
    hits = int(measures.hits)
    substitutions = int(measures.substitutions)
    deletions = int(measures.deletions)
    insertions = int(measures.insertions)
    ref_words = hits + substitutions + deletions
    edits = substitutions + deletions + insertions
    return {
        "S": substitutions,
        "D": deletions,
        "I": insertions,
        "H": hits,
        "N": ref_words,
        "edits": edits,
        "wer": (edits / ref_words) if ref_words else None,
    }


def hf_wer(references: Sequence[str], hypotheses: Sequence[str]) -> dict:
    """Compute pooled HF WER plus separately labeled macro/utterance diagnostics.

    ``pooled_wer`` is the primary HF-compatible value and is a fraction, not percent.
    ``macro_utt_wer`` is not the HF metric's default aggregation and must never be
    substituted for it. Zero-total-reference input is rejected rather than returning
    an invented zero or finite penalty.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references/hypotheses length mismatch")
    rows = [hf_wer_per_utterance(str(r), str(h)) for r, h in zip(references, hypotheses)]
    totals = {k: sum(int(row[k]) for row in rows) for k in ("S", "D", "I", "H", "N")}
    n_ref = int(totals["N"])
    if n_ref == 0:
        raise ValueError("HF WER undefined: zero reference words")
    edits = int(totals["S"] + totals["D"] + totals["I"])
    per_values = [float(row["wer"]) for row in rows if row["wer"] is not None]
    return {
        "scorer": SCORER_NAME,
        "implementation": "jiwer.process_words",
        "jiwer_version": package_version("jiwer"),
        "transform": TRANSFORM_NAME,
        "pooled_wer": edits / n_ref,
        "pooled_wer_percent": 100.0 * edits / n_ref,
        "macro_utt_wer": (sum(per_values) / len(per_values)) if per_values else None,
        "macro_utt_wer_percent": (100.0 * sum(per_values) / len(per_values)) if per_values else None,
        **totals,
        "edits": edits,
        "n_utts": len(rows),
        "n_empty_ref": len(rows) - len(per_values),
        "utterances": rows,
    }


def pooled_hf_wer_from_rows(rows: Iterable[dict]) -> dict:
    """Pool already-computed per-utterance HF rows without double-counting."""
    materialized = list(rows)
    totals = {k: sum(int(row[k]) for row in materialized) for k in ("S", "D", "I", "H", "N")}
    if totals["N"] == 0:
        raise ValueError("HF WER undefined: zero reference words")
    edits = totals["S"] + totals["D"] + totals["I"]
    per_values = [float(row["wer"]) for row in materialized if row.get("wer") is not None]
    return {
        "scorer": SCORER_NAME,
        "implementation": "jiwer.process_words",
        "jiwer_version": package_version("jiwer"),
        "transform": TRANSFORM_NAME,
        "pooled_wer": edits / totals["N"],
        "pooled_wer_percent": 100.0 * edits / totals["N"],
        "macro_utt_wer": (sum(per_values) / len(per_values)) if per_values else None,
        "macro_utt_wer_percent": (100.0 * sum(per_values) / len(per_values)) if per_values else None,
        **totals,
        "edits": edits,
        "n_utts": len(materialized),
        "n_empty_ref": len(materialized) - len(per_values),
    }


# ---------------------------------------------------------------------------
# Hugging Face Open ASR Leaderboard component scorer (primary ASR comparison)
# ---------------------------------------------------------------------------

OASR_SCORER_NAME = "hf_open_asr_leaderboard"
OASR_NORMALIZER_REVISION = "huggingface/open_asr_leaderboard@fc2f8dd5a42b"


def _oasr_eval_utils():
    from normalizer import eval_utils as eu
    return eu


def oasr_wer_per_utterance(reference: str, hypothesis: str) -> dict:
    """Score one pair with official Open ASR Leaderboard components.

    EnglishTextNormalizer is followed by kaldialign with merge_compounds=True.
    This intentionally differs from raw HF ``evaluate.load('wer')`` semantics.
    """
    counts = _oasr_eval_utils()._align_pair((str(reference), str(hypothesis), "en", False))
    ref_words = int(counts["ref_len"])
    substitutions = int(counts["sub"])
    deletions = int(counts["del"])
    insertions = int(counts["ins"])
    edits = int(counts["total"])
    return {
        "S": substitutions,
        "D": deletions,
        "I": insertions,
        "H": ref_words - substitutions - deletions,
        "N": ref_words,
        "edits": edits,
        "wer": (edits / ref_words) if ref_words else None,
    }


def pooled_oasr_wer_from_rows(rows: Iterable[dict]) -> dict:
    """Pool official-OASR per-utterance rows using micro aggregation."""
    materialized = list(rows)
    totals = {k: sum(int(row[k]) for row in materialized) for k in ("S", "D", "I", "H", "N")}
    if totals["N"] == 0:
        raise ValueError("OASR WER undefined: zero normalized reference words")
    edits = int(totals["S"] + totals["D"] + totals["I"])
    per_values = [float(row["wer"]) for row in materialized if row.get("wer") is not None]
    return {
        "scorer": OASR_SCORER_NAME,
        "implementation": "EnglishTextNormalizer + kaldialign.edit_distance(merge_compounds=True)",
        "normalizer_revision": OASR_NORMALIZER_REVISION,
        "pooled_wer": edits / totals["N"],
        "pooled_wer_percent": 100.0 * edits / totals["N"],
        "macro_utt_wer": (sum(per_values) / len(per_values)) if per_values else None,
        "macro_utt_wer_percent": (100.0 * sum(per_values) / len(per_values)) if per_values else None,
        **totals,
        "edits": edits,
        "n_utts": len(materialized),
        "n_empty_ref": len(materialized) - len(per_values),
    }


def oasr_wer(references: Sequence[str], hypotheses: Sequence[str], *, crosscheck: bool = True) -> dict:
    """Compute official Open ASR Leaderboard WER with a manifest crosscheck."""
    if len(references) != len(hypotheses):
        raise ValueError("references/hypotheses length mismatch")
    rows = [oasr_wer_per_utterance(r, h) for r, h in zip(references, hypotheses)]
    out = pooled_oasr_wer_from_rows(rows)
    if crosscheck:
        eu = _oasr_eval_utils()
        manifest = [
            {"parent_id": f"u{i}", "text": str(ref), "pred_text": str(hyp), "duration": 0.0}
            for i, (ref, hyp) in enumerate(zip(references, hypotheses))
        ]
        counts = eu.align_manifests([manifest], language="en", multilingual=False, num_workers=1)[0]
        match = (
            int(counts["sub"]) == out["S"] and int(counts["del"]) == out["D"]
            and int(counts["ins"]) == out["I"] and int(counts["total"]) == out["edits"]
            and int(counts["ref_len"]) == out["N"]
        )
        out["align_manifests_crosscheck"] = {
            "match": bool(match), "sub": int(counts["sub"]), "del": int(counts["del"]),
            "ins": int(counts["ins"]), "total": int(counts["total"]),
            "ref_len": int(counts["ref_len"]),
        }
        if not match:
            raise RuntimeError(f"OASR manifest crosscheck failed: {counts} vs {out}")
    out["utterances"] = rows
    return out
