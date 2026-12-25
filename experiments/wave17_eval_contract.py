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
from typing import Iterable, Sequence

import jiwer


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
