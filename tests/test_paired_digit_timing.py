"""Pure scheduling/statistics tests; no ORT, model, audio, or lock acquisition."""
from __future__ import annotations

import math

import pytest

from experiments import paired_digit_timing as pdt


def _row(ordinal, rep, arm, wall_s, audio_s, *, text="one 2"):
    order = pdt.arm_order_for_rep(rep)
    return {
        "chunk_ordinal": ordinal,
        "id": f"chunk-{ordinal}",
        "parent_id": "parent-a",
        "chunk_index": ordinal,
        "rep": rep,
        "arm": arm,
        "order_index": order.index(arm),
        "audio_s": audio_s,
        "wall_s": wall_s,
        "enc_s": wall_s * 0.5,
        "dec_s": 0.1,
        "chunk_ms": [100.0 + ordinal, 200.0 + rep],
        "whole_file_refinement_wall_s": 0.5 if arm == "digit" else 0.0,
        "whole_file_refinement_ran": arm == "digit",
        "final_pass_wall_s": 0.5 if arm == "digit" else 0.0,
        "final_pass_stats": {"applied": arm == "digit"},
        "text_source": "final_pass_whole" if arm == "digit" else "streaming",
        "text": text,
        "rescue_count": 0,
        "archived_digit_comparison": (
            pdt.compare_transcript("one 2", text) if arm == "digit" else None
        ),
    }


def _complete_rows():
    # Every paired delta is exactly 1 s, while absolute times vary strongly by rep.
    walls = {
        (0, 1): (2.0, 3.0),
        (0, 2): (4.0, 5.0),
        (1, 1): (10.0, 11.0),
        (1, 2): (20.0, 21.0),
    }
    rows = []
    for (ordinal, rep), (off_wall, digit_wall) in walls.items():
        audio_s = 10.0 if ordinal == 0 else 20.0
        for arm in pdt.arm_order_for_rep(rep):
            rows.append(_row(ordinal, rep, arm, off_wall if arm == "off" else digit_wall, audio_s))
    return rows


def test_counterbalanced_schedule_and_selection():
    assert pdt.arm_order_for_rep(1) == ("off", "digit")
    assert pdt.arm_order_for_rep(2) == ("digit", "off")
    assert pdt.arm_order_for_rep(3) == ("off", "digit")
    with pytest.raises(ValueError):
        pdt.arm_order_for_rep(0)

    chunks = [
        {"parent_id": "p-b", "chunk_index": 0, "id": "b0"},
        {"parent_id": "p-a", "chunk_index": 2, "id": "a2"},
        {"parent_id": "p-a", "chunk_index": 0, "id": "a0"},
        {"parent_id": "p-a", "chunk_index": 1, "id": "a1"},
    ]
    selected = pdt.select_chunks(chunks, limit=3)
    assert [c["id"] for c in selected] == ["a0", "a1", "a2"]
    assert [c["_ordinal"] for c in selected] == [0, 1, 2]
    assert all("_ordinal" not in c for c in chunks)


def test_complete_paired_statistics_and_overhead():
    summary = pdt.summarize_timing(_complete_rows(), n_chunks=2, reps=2)
    assert summary["complete"] is True
    assert summary["label"] == "MEASURED"
    assert summary["n_complete_pairs"] == 4
    assert summary["n_paired_runs"] == 8
    assert not summary["missing_runs"]
    assert all(p["order_matches_plan"] for p in summary["paired_deltas"])
    assert all(p["audio_s_match"] for p in summary["paired_deltas"])

    off = summary["arms"]["off"]
    digit = summary["arms"]["digit"]
    assert off["wall_s"]["mean"] == pytest.approx(9.0)
    assert off["wall_s"]["median"] == pytest.approx(7.0)
    assert digit["wall_s"]["mean"] == pytest.approx(10.0)
    assert digit["wall_s"]["median"] == pytest.approx(8.0)
    assert off["e2e_rtf"] == pytest.approx(36.0 / 60.0)
    assert digit["e2e_rtf"] == pytest.approx(40.0 / 60.0)
    assert off["enc_rtf"] == pytest.approx(18.0 / 60.0)
    assert digit["dec_rtf"] == pytest.approx(0.4 / 60.0)

    overhead = summary["digit_overhead"]
    assert overhead["absolute_ms_per_chunk"] == pytest.approx(1000.0)
    assert overhead["median_absolute_ms_per_chunk"] == pytest.approx(1000.0)
    assert overhead["percent_vs_off"] == pytest.approx(100.0 * (40.0 / 36.0 - 1.0))
    assert overhead["aggregate_rtf_delta"] == pytest.approx(40.0 / 60.0 - 36.0 / 60.0)
    assert len(summary["per_chunk_deltas"]) == 2
    for chunk in summary["per_chunk_deltas"]:
        assert chunk["wall_delta_ms_by_rep"] == {"1": 1000.0, "2": 1000.0}
        assert chunk["wall_delta_ms_mean"] == pytest.approx(1000.0)
    assert summary["digit_transcript_sanity"]["all_equal"] is True


def test_partial_checkpoint_uses_complete_pairs_only():
    rows = _complete_rows()
    removed = rows.pop(next(i for i, row in enumerate(rows) if row["chunk_ordinal"] == 1 and row["rep"] == 2 and row["arm"] == "digit"))
    assert removed["arm"] == "digit"
    summary = pdt.summarize_timing(rows, n_chunks=2, reps=2)
    assert summary["complete"] is False
    assert summary["label"] == "PARTIAL_MEASURED"
    assert summary["n_checkpoint_runs"] == 7
    assert summary["n_complete_pairs"] == 3
    assert summary["n_paired_runs"] == 6
    assert summary["arms"]["off"]["n_runs"] == 3
    assert summary["arms"]["digit"]["n_runs"] == 3
    assert summary["missing_runs"] == [{"chunk_ordinal": 1, "rep": 2, "arm": "digit"}]
    assert summary["digit_transcript_sanity"]["all_equal"] is None
    assert summary["digit_transcript_sanity"]["label"] == "PARTIAL_MEASURED"


def test_empty_and_duplicate_inputs_are_safe():
    summary = pdt.summarize_timing([], n_chunks=1, reps=2)
    assert summary["label"] == "NOT_MEASURED"
    assert summary["complete"] is False
    assert summary["digit_overhead"]["absolute_ms_per_chunk"] is None
    assert summary["arms"]["off"]["wall_s"]["mean"] is None
    with pytest.raises(ValueError, match="duplicate checkpoint row"):
        pdt.pair_runs([_row(0, 1, "off", 2.0, 10.0), _row(0, 1, "off", 3.0, 10.0)])


def test_transcript_equality_diff_and_missing_reference():
    same = pdt.compare_transcript("star 2", "star 2")
    assert same["text_equal"] is True
    assert same["diff"] == []
    changed = pdt.compare_transcript("star 2", "star two")
    assert changed["text_equal"] is False
    assert changed["diff"]
    assert any(op["current"] for op in changed["diff"])
    missing = pdt.compare_transcript(None, "anything")
    assert missing["archived_found"] is False
    assert missing["text_equal"] is None


def test_mandatory_schema_fields_are_present_without_git_or_ort():
    result = pdt.new_result_schema(git={"git_sha": "test", "git_dirty": False})
    assert set(result) == {
        "experiment_id", "track", "timestamp_iso", "git_sha", "git_dirty", "runtime", "config",
        "dataset", "accuracy", "latency_s", "compute", "gate_verdict", "notes",
    }
    assert set(result["compute"]) == {
        "e2e_rtf", "enc_rtf", "probe_rtf", "dec_rtf", "verify_rtf", "chunk_ms_mean",
        "chunk_ms_p50", "chunk_ms_p95", "chunk_ms_max", "peak_rss_mb", "steady_rss_mb", "cold_start_s",
    }
    assert result["runtime"]["ep"] == "CPUExecutionProvider"
    assert result["config"]["final_pass"] == "paired:off,digit"
    assert result["git_sha"] == "test"
    assert math.isfinite(result["dataset"]["audio_s"])
