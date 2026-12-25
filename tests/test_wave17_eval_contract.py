from __future__ import annotations

import math

import pytest

from experiments.wave17_eval_contract import (
    hf_wer,
    hf_wer_per_utterance,
    oasr_wer,
    oasr_wer_per_utterance,
    pooled_hf_wer_from_rows,
    pooled_oasr_wer_from_rows,
)


def test_hf_wer_pools_counts_not_macro_average():
    out = hf_wer(["one two three four", "short"], ["one two four", "short"])
    # One deletion over five reference words; the one-word utterance does not dominate.
    assert out["D"] == 1
    assert out["S"] == 0
    assert out["I"] == 0
    assert out["H"] == 4
    assert out["N"] == 5
    assert out["pooled_wer"] == pytest.approx(0.2)
    assert out["macro_utt_wer"] == pytest.approx(0.125)


def test_hf_wer_preserves_case_and_punctuation():
    row = hf_wer_per_utterance("Hello, world!", "hello world")
    assert row["N"] == 2
    assert row["H"] == 0
    assert row["S"] == 2
    assert row["wer"] == pytest.approx(1.0)


def test_hf_wer_insertions_and_empty_reference_are_counted():
    row = hf_wer_per_utterance("", "unexpected words")
    assert row["N"] == 0
    assert row["I"] == 2
    assert row["wer"] is None
    out = hf_wer(["", "real"], ["unexpected words", "real"])
    assert out["I"] == 2
    assert out["N"] == 1
    assert out["pooled_wer"] == pytest.approx(2.0)
    assert out["n_empty_ref"] == 1


def test_hf_wer_rejects_all_empty_references_and_length_mismatch():
    with pytest.raises(ValueError, match="zero reference words"):
        hf_wer([""], ["inserted"])
    with pytest.raises(ValueError, match="length mismatch"):
        hf_wer(["a"], [])


def test_pool_from_rows_matches_direct_hf_wer():
    refs = ["a b c", "d e"]
    hyps = ["a x c", "d"]
    direct = hf_wer(refs, hyps)
    rows = [hf_wer_per_utterance(r, h) for r, h in zip(refs, hyps)]
    pooled = pooled_hf_wer_from_rows(rows)
    assert pooled["pooled_wer"] == pytest.approx(direct["pooled_wer"])
    assert pooled["S"] == direct["S"]
    assert pooled["D"] == direct["D"]
    assert math.isfinite(pooled["pooled_wer_percent"])


def test_oasr_normalizes_case_punctuation_and_compound_boundaries():
    assert oasr_wer_per_utterance("Hello, world!", "hello world")["wer"] == pytest.approx(0.0)
    assert oasr_wer_per_utterance("a white paper", "a whitepaper")["wer"] == pytest.approx(0.0)
    assert oasr_wer_per_utterance("a whitepaper", "a white paper")["wer"] == pytest.approx(0.0)
    # Raw HF WER deliberately remains a different metric.
    assert hf_wer_per_utterance("Hello, world!", "hello world")["wer"] == pytest.approx(1.0)


def test_oasr_pools_and_manifest_crosscheck():
    refs = ["Hello, world!", "a white paper", "short"]
    hyps = ["hello world", "a whitepaper", "short"]
    out = oasr_wer(refs, hyps)
    assert out["pooled_wer"] == pytest.approx(0.0)
    assert out["align_manifests_crosscheck"]["match"] is True
    assert out["scorer"] == "hf_open_asr_leaderboard"
    rows = [oasr_wer_per_utterance(r, h) for r, h in zip(refs, hyps)]
    assert pooled_oasr_wer_from_rows(rows)["pooled_wer"] == pytest.approx(0.0)


def test_oasr_counts_real_substitutions():
    out = oasr_wer(["the power", "there"], ["the powerful", "their"])
    assert out["S"] == 2
    assert out["N"] == 3
    assert out["pooled_wer"] == pytest.approx(2 / 3)
