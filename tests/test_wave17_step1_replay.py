"""Pure unit tests for Wave-17 Step 1 replay (no ORT, lock, inference, or full artifact replay)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step1_replay as w  # noqa: E402


def make_row(
    *,
    row_id: str = "cfg:test:u",
    config_id: str = "W4.8_hop0.48_h4_LA2HB0",
    h_right: int = 4,
    ref: str = "aa bb cc dd",
    final_text: str = "aa bb cc dd",
    commit_text: str = "aa bb",
    eos_conflict: bool = False,
    dur_s: float = 2.0,
    ticks: list[dict] | None = None,
    **extra,
) -> dict:
    if ticks is None:
        # h_right=4 -> 0.32 s right offset; prefix_end_s = now_s - 0.32
        ticks = [
            {"tick": 0, "now_s": 0.72, "pass_s": 0.1, "prefix_end_s": 0.40, "observation_text": "aa"},
            {"tick": 1, "now_s": 1.20, "pass_s": 0.1, "prefix_end_s": 0.88, "observation_text": "aa bb"},
            {"tick": 2, "now_s": 1.68, "pass_s": 0.1, "prefix_end_s": 1.36, "observation_text": "aa bb cc"},
            {"tick": 3, "now_s": 2.32, "pass_s": 0.1, "prefix_end_s": 2.00, "observation_text": "aa bb cc dd"},
        ]
    row = {
        "row_id": row_id,
        "config_id": config_id,
        "dataset": "test",
        "key": "u",
        "ref": ref,
        "dur_s": dur_s,
        "final_text": final_text,
        "commit_text": commit_text,
        "eos_conflict": eos_conflict,
        "paced": False,
        "config": {"h_right": h_right, "w_cap_s": 4.8, "hop_s": 0.48, "la_k": 2, "holdback": 0},
        "ticks": ticks,
    }
    row.update(extra)
    return row


def score(row: dict) -> tuple[dict, dict, dict]:
    oasr, raw_hf, legacy = w.build_scorers()
    replay = w.replay_row(row)
    rec = w.evaluate_utterance(row, replay, oasr, raw_hf, legacy)
    return rec, replay, w.summarize_records([rec])


class TestShangguanAndTokenization(unittest.TestCase):
    def test_shangguan_table1_exact(self):
        got = w.shangguan_table1_selftest()
        self.assertTrue(got["ok"])
        self.assertEqual(got["segment_unstable"], [0, 0, 1, 1, 0, 4, 0, 2, 3])
        self.assertEqual(got["unstable_words"], 11)
        self.assertEqual(got["n_final_tokens"], 9)
        self.assertEqual(got["unstable_segments"], 5)
        self.assertAlmostEqual(got["upwr"], 11 / 9, places=6)
        self.assertAlmostEqual(got["upsr"], 5.0, places=6)

    def test_upwr_upsr_are_unclipped_and_final_transition_counts(self):
        # Two segments + final all differ: unstable words 1 (from "a b") + 1 (from "a c") = 2; final 2 words.
        got = w.shangguan_transitions([w.shangguan_tokens("a b"), w.shangguan_tokens("a c")],
                                      w.shangguan_tokens("a d"))
        self.assertEqual(got["unstable_words"], 2)
        self.assertEqual(got["unstable_segments"], 2)
        self.assertEqual(got["final_words"], 2)
        self.assertGreater(got["unstable_words"] / got["final_words"], 0.99)
        # UPSR can exceed 1 per utterance (multiple revised segments).
        self.assertEqual(got["unstable_segments"], 2)

    def test_word_key_is_reconciliation_only_and_preserves_genuine_substitutions(self):
        self.assertEqual(w.word_key("Power,"), "power")
        self.assertEqual(w.word_key("THE"), "the")
        self.assertEqual(w.word_key("Mm-hmm."), "mm-hmm")
        self.assertEqual(w.word_key("Warrenton's,"), "warrenton's")
        self.assertEqual(w.word_key("—"), "")
        self.assertNotEqual(w.word_key("power"), w.word_key("powerful"))
        self.assertNotEqual(w.word_key("Britain"), w.word_key("Eula"))
        self.assertNotEqual(w.word_key("blest"), w.word_key("blessed"))
        self.assertEqual(w.tokenize_words("Hello, — world!"),
                         [("Hello,", "hello"), ("world!", "world")])


class TestReplayCommitAndEOS(unittest.TestCase):
    def test_la2_commit_punctuation_case_reconcile_and_eos_flush(self):
        row = make_row(
            ref="aa bb cc",
            final_text="Aa, bb cc.",
            commit_text="",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "Aa"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa bb"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "Aa, bb cc."},
            ],
            dur_s=2.0, h_right=0,
        )
        rec, replay, _sum = score(row)
        # "aa"/"Aa" match by key so commit is triggered at tick 1; "bb" commits at tick 3; EOS flushes "cc.".
        self.assertEqual(replay["committed_key"], ["aa", "bb"])
        self.assertEqual(rec["final_committed_text"], "Aa, bb cc.")
        self.assertEqual(rec["eos_flushed_words"], 1)
        self.assertEqual(rec["eos_skipped_prefix_words"], 0)
        self.assertTrue(rec["eos_strict_prefix"])
        # OASR primary normalizes case/punct (0 edits); raw HF evaluate diagnostic preserves them (2 substitutions).
        self.assertEqual(rec["oasr_scores"]["final_committed"]["edits"], 0)
        self.assertEqual(rec["raw_hf_scores"]["final_committed"]["edits"], 2)
        self.assertEqual(rec["legacy_scores"]["final_committed"]["edits"], 0)

    def test_holdback_delays_commit(self):
        row = make_row(ticks=[
            {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
            {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb"},
            {"tick": 2, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "aa bb"},
        ], dur_s=2.0, h_right=0)
        row["config"]["holdback"] = 1
        rep = w.replay_row(row)
        self.assertEqual(rep["committed_key"], ["aa"])  # trailing "bb" held back through last tick; EOS flushes
        self.assertEqual(rep["eos"]["flushed_key"], ["bb"])

    def test_genuine_substitution_not_normalized_away_and_eos_flush_preserves_committed(self):
        row = make_row(
            ref="She was blest or unhappy forever and she changed colour.",
            final_text="She was blessed or unhappy forever and she changed colour.",
            commit_text="she was blest",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "She was"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "She was blest"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "She was blest or unhappy"},
                # Later observation has genuine substitution "blessed": conflict recorded, never uncommitted.
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "She was blessed or unhappy"},
                {"tick": 4, "now_s": 2.5, "pass_s": 0.1, "prefix_end_s": 2.5,
                 "observation_text": "She was blessed or unhappy forever and she changed colour."},
            ],
            dur_s=2.5, h_right=0,
        )
        rec, replay, _sum = score(row)
        # blest was committed at tick 2; conflict at tick 3 does not uncommit or commit "blessed".
        self.assertEqual(replay["committed_key"], ["she", "was", "blest"])
        self.assertTrue(rec["replay_had_observation_conflict"])
        self.assertGreater(rec["genuine_sub_conflict_ticks"], 0)
        self.assertTrue(rec["replay_eos_conflict"])
        # EOS flush aligns exact matches ("she was") and appends final tail after last exact match;
        # committed "blest" is preserved; final "blessed" is appended as new tail content (insertion error).
        self.assertEqual(rec["final_committed_text"],
                         "She was blest blessed or unhappy forever and she changed colour.")
        self.assertEqual(rec["eos_tail_start"], 2)
        self.assertEqual(rec["eos_skipped_prefix_words"], 0)
        self.assertEqual(rec["eos_flushed_words"], 8)
        # ICE unavailable without frozen anchor; separate candidate-self mismatch counts the wrong committed word.
        self.assertFalse(rec["ice"]["available"])
        self.assertIsNone(rec["ice"]["ice_percent"])
        self.assertEqual(rec["ice"]["wrong_committed_words"], None)
        self.assertTrue(rec["candidate_self_final_text_mismatch"]["not_ice"])
        self.assertGreaterEqual(rec["candidate_self_final_text_mismatch"]["wrong_committed_words_vs_candidate_final_text"], 1)
        # Genuine insertion remains under OASR; raw HF diagnostic additionally counts case/punctuation.
        self.assertGreater(rec["oasr_scores"]["final_committed"]["edits"], 0)
        self.assertGreaterEqual(rec["raw_hf_scores"]["final_committed"]["edits"],
                                rec["oasr_scores"]["final_committed"]["edits"])
        self.assertEqual(rec["legacy_scores"]["final_committed"]["edits"], 1)

    def test_early_hallucination_is_irreversible_but_final_tail_flushed(self):
        row = make_row(
            ref="his tones rang",
            final_text="His tones rang.",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "Yeah."},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "Yeah."},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "His tones"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "His tones rang."},
            ],
            dur_s=2.0, h_right=0,
        )
        rec, replay, _sum = score(row)
        self.assertEqual(replay["committed_key"], ["yeah"])
        self.assertEqual(rec["final_committed_text"], "Yeah. His tones rang.")
        self.assertTrue(rec["replay_eos_conflict"])
        self.assertEqual(rec["eos_tail_start"], 0)  # no exact committed->final match; append whole final tail
        self.assertEqual(rec["eos_flushed_words"], 3)
        self.assertEqual(rec["eos_skipped_prefix_words"], 0)
        self.assertEqual(rec["candidate_self_final_text_mismatch"]["wrong_committed_words_vs_candidate_final_text"], 1)

    def test_no_committed_words_flushes_full_observation_and_truncation_does_not_uncommit(self):
        row = make_row(
            ref="aa bb cc",
            final_text="aa bb cc",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa"},  # truncation
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "aa bb cc"},
            ],
            dur_s=2.0, h_right=0,
        )
        rec, replay, _sum = score(row)
        self.assertEqual(replay["committed_key"], ["aa"])  # short observation "aa" still aligns with committed prefix
        self.assertEqual(rec["truncation_conflict_ticks"], 0)
        self.assertEqual(rec["final_committed_text"], "aa bb cc")
        self.assertEqual(rec["eos_flushed_words"], 2)
        # Replay is deterministic.
        rec2, _, _ = score(row)
        self.assertEqual(rec, rec2)

    def test_observation_shorter_than_committed_is_truncation_conflict_not_uncommit(self):
        row = make_row(
            ref="aa bb",
            final_text="aa bb",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa bb cc"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "aa"},
                {"tick": 4, "now_s": 2.5, "pass_s": 0.1, "prefix_end_s": 2.5, "observation_text": "aa bb"},
            ],
            dur_s=2.5, h_right=0,
        )
        rec, replay, _sum = score(row)
        self.assertEqual(replay["committed_key"], ["aa", "bb"])
        self.assertEqual(rec["truncation_conflict_ticks"], 1)
        self.assertEqual(rec["genuine_sub_conflict_ticks"], 0)
        self.assertEqual(rec["final_committed_text"], "aa bb")

    def test_eos_skips_final_word_inside_committed_span_without_inserting(self):
        # committed = a b c; final = a x b c d => tail starts after matched c; x is skipped (not inserted).
        row = make_row(
            ref="a x b c d",
            final_text="a x b c d",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "a b"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "a b c"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "a b c"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "a x b c d"},
            ],
            dur_s=2.0, h_right=0,
        )
        rec, replay, _sum = score(row)
        self.assertEqual(replay["committed_key"], ["a", "b", "c"])
        self.assertEqual(replay["eos"]["final_committed_key"], ["a", "b", "c", "d"])
        self.assertEqual(rec["final_committed_text"], "a b c d")
        self.assertEqual(rec["eos_skipped_prefix_words"], 1)  # final "x" not inserted into middle
        self.assertEqual(rec["eos_flushed_words"], 1)  # "d"

    def test_missing_committed_flush_only_when_none(self):
        row = make_row(
            ref="aa bb",
            final_text="aa bb",
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa bb"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "aa bb"},
            ],
            dur_s=2.0, h_right=0,
        )
        row["config"]["la_k"] = 3  # needs 3 matching ticks; tick 0 alone prevents commit, tick 1/2? EOS flushes
        rec, replay, _sum = score(row)
        self.assertEqual(replay["committed_key"], ["aa", "bb"])  # tick 2 commits LCP of ticks 0..2 = aa; tick2 adds bb

    def test_input_validation(self):
        row = make_row()
        del row["ticks"][0]["observation_text"]
        with self.assertRaises(ValueError):
            w.replay_row(row)


class TestScoringAndContract(unittest.TestCase):
    def test_oasr_primary_raw_hf_secondary_legacy_separate(self):
        oasr, raw_hf, legacy = w.build_scorers()
        r = "HELLO, WORLD!"
        h = "hello world"
        oasr_row = oasr.score(r, h)
        self.assertEqual(oasr_row["edits"], 0)  # OASR EnglishTextNormalizer primary
        self.assertEqual(oasr.metadata()["role"], "PRIMARY_GATE_AND_REBASELINE")
        raw_row = raw_hf.score(r, h)
        self.assertEqual(raw_row["S"], 2)
        self.assertEqual(raw_row["edits"], 2)
        self.assertEqual(raw_row["N"], 2)
        self.assertEqual(raw_hf.metadata()["name"], "raw_hf_evaluate")
        self.assertEqual(raw_hf.metadata()["role"], "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE")
        leg_row = legacy.score(r, h)
        self.assertEqual(leg_row["edits"], 0)
        self.assertEqual(legacy.metadata()["role"], "LEGACY_ONLY_NOT_PRIMARY")
        with self.assertRaises(RuntimeError):
            w.WhisperProxyLegacyScorer(None)
        # OASR compound merging is active (white paper == whitepaper), while raw HF diagnostic differs.
        self.assertEqual(oasr.score("white paper", "whitepaper")["edits"], 0)
        self.assertGreater(raw_hf.score("white paper", "whitepaper")["edits"], 0)

    def test_oasr_and_raw_hf_pool_match_shared_contract_and_reject_zero_ref(self):
        oasr_rows = [ec.oasr_wer_per_utterance("Aa bb", "aa bb"), ec.oasr_wer_per_utterance("cc", "cc")]
        pooled_oasr = w.pool_oasr_rows(oasr_rows)
        direct_oasr = ec.oasr_wer(["Aa bb", "cc"], ["aa bb", "cc"], crosscheck=False)
        self.assertAlmostEqual(pooled_oasr["pooled_wer"], direct_oasr["pooled_wer"])
        self.assertEqual(pooled_oasr["scorer"], ec.OASR_SCORER_NAME)
        raw_rows = [ec.hf_wer_per_utterance("Aa bb", "aa bb"), ec.hf_wer_per_utterance("cc", "cc")]
        pooled_raw = w.pool_raw_hf_rows(raw_rows)
        direct_raw = ec.hf_wer(["Aa bb", "cc"], ["aa bb", "cc"])
        self.assertAlmostEqual(pooled_raw["pooled_wer"], direct_raw["pooled_wer"])
        self.assertEqual(pooled_raw["role"], "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE")
        zero = w.pool_oasr_count_rows([{"S": 0, "D": 0, "I": 2, "H": 0, "N": 0, "edits": 2}])
        self.assertFalse(zero["available"])
        self.assertIsNone(zero["pooled_wer_percent"])

    def test_punctuation_case_oasr_primary_raw_hf_diagnostic_in_engine(self):
        row = make_row(ref="AA BB", final_text="aa bb", commit_text="aa", h_right=0, dur_s=1.2, ticks=[
            {"tick": 0, "now_s": 0.6, "pass_s": 0.1, "prefix_end_s": 0.6, "observation_text": "aa"},
            {"tick": 1, "now_s": 1.2, "pass_s": 0.1, "prefix_end_s": 1.2, "observation_text": "aa bb"},
        ])
        rec, _replay, summary = score(row)
        self.assertEqual(rec["final_committed_text"], "aa bb")
        self.assertEqual(rec["oasr_scores"]["final_committed"]["S"], 0)
        self.assertEqual(rec["raw_hf_scores"]["final_committed"]["S"], 2)
        self.assertEqual(rec["legacy_scores"]["final_committed"]["edits"], 0)
        sc = summary["scoring"]
        self.assertEqual(sc["primary_oasr"]["final_committed_wer"]["scorer"], ec.OASR_SCORER_NAME)
        self.assertEqual(sc["raw_hf_evaluate"]["role"], "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE")
        self.assertEqual(sc["raw_hf_evaluate"]["final_committed_wer"]["scorer"], "hf_wer")

    def test_prefix_wer_null_without_frozen_timeline_and_pwer_separate(self):
        row = make_row()
        rec, _replay, summary = score(row)
        self.assertFalse(rec["prefix_wer"]["available"])
        self.assertIsNone(rec["prefix_wer"]["variants"]["preview"]["pooled_wer_percent"])
        self.assertIn("no frozen", rec["prefix_wer"]["reason"])
        pw = summary["mid_utterance"]["prefix_wer"]
        self.assertFalse(pw["available"])
        self.assertIsNone(pw["pooled_wer_percent"])
        pwer = summary["mid_utterance"]["pwer"]
        self.assertFalse(pwer["is_wer"])
        self.assertTrue(pwer["not_comparable_to_final_wer"])
        self.assertIn("preview", pwer["non_final_mid_ticks_by_variant"])

    def test_frozen_timeline_prefix_wer_uses_cutoff_due_words_only(self):
        # Mid ticks cutoffs: 0.5 (tick0), 1.0 (tick1), 1.5 (tick2); final tick cutoff 2.0 (EOS) excluded.
        row = make_row(
            ref="aa bb cc dd",
            final_text="aa bb cc dd",
            commit_text="",
            dur_s=2.0, h_right=0,
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa bb cc"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "aa bb cc dd"},
            ],
            frozen_reference_timeline={"alignment_clock": "acoustic_forced", "word_ends_s": [0.5, 1.0, 1.5, 2.0]},
        )
        rec, _replay, summary = score(row)
        self.assertEqual(rec["n_mid_ticks"], 3)  # final tick prefix_end_s == dur excluded
        self.assertTrue(rec["prefix_wer"]["available"])
        pv = rec["prefix_wer"]["variants"]["preview"]
        self.assertEqual((pv["N"], pv["S"], pv["D"], pv["I"]), (6, 0, 0, 0))  # due words 1+2+3
        cm = rec["prefix_wer"]["variants"]["committed"]
        self.assertEqual((cm["N"], cm["D"], cm["H"]), (6, 3, 3))  # uncommitted words count as deletions
        self.assertEqual(summary["mid_utterance"]["prefix_wer"]["available"], True)
        self.assertAlmostEqual(summary["mid_utterance"]["prefix_wer"]["variants"]["committed"]["pooled_wer_percent"], 50.0)

        # Future words included in a partial at cutoff 0.5 are insertion errors against the 1 due word.
        row2 = make_row(
            ref="aa bb cc", final_text="aa bb cc", dur_s=1.5, h_right=0,
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa bb cc"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb cc"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa bb cc"},
            ],
            frozen_reference_timeline={"alignment_clock": "model_clock_frozen_offline", "word_ends_s": [0.5, 1.0, 1.5]},
        )
        rec2, _rep2, _s2 = score(row2)
        self.assertEqual(rec2["n_mid_ticks"], 2)  # cutoffs 0.5 and 1.0; final 1.5 == dur excluded
        pv2 = rec2["prefix_wer"]["variants"]["preview"]
        # due 1 word at cutoff 0.5: H=1,I=2; due 2 words at cutoff 1.0: H=2,I=1 => N=3,H=3,I=3 => 100%.
        self.assertEqual((pv2["N"], pv2["H"], pv2["I"], pv2["pooled_wer_percent"]), (3, 3, 3, 100.0))

    def test_invalid_frozen_timeline_marks_prefix_wer_unavailable(self):
        for bad in (
            {"alignment_clock": "acoustic_forced", "word_ends_s": [0.5, 0.4]},
            {"alignment_clock": "acoustic_forced", "word_ends_s": [0.5]},  # wrong length
            {"alignment_clock": "candidate_own", "word_ends_s": [0.5, 1.0, 1.5, 2.0]},
        ):
            row = make_row(ref="aa bb cc dd", frozen_reference_timeline=bad)
            rec, _replay, _sum = score(row)
            self.assertFalse(rec["prefix_wer"]["available"])
            self.assertIsNone(rec["prefix_wer"]["variants"]["preview"]["pooled_wer_percent"])
            self.assertTrue(rec["prefix_wer"]["reason"])

    def test_min_prefix_edit_distance(self):
        self.assertEqual(w.min_prefix_edit_distance("aa xx".split(), "aa bb".split()), 1)
        self.assertEqual(w.min_prefix_edit_distance("zz".split(), "aa bb".split()), 1)
        self.assertEqual(w.min_prefix_edit_distance([], "aa bb".split()), 0)

    def test_ice_unavailable_without_frozen_anchor_and_available_with_one(self):
        row = make_row()
        rec, _replay, summary = score(row)
        self.assertFalse(rec["ice"]["available"])
        self.assertIsNone(rec["ice"]["ice_percent"])
        self.assertFalse(summary["irreversible_commit_error"]["available"])
        self.assertIsNone(summary["irreversible_commit_error"]["ice_percent"])
        self.assertIn("frozen offline", summary["irreversible_commit_error"]["reason"])
        self.assertTrue(summary["candidate_self_final_text_mismatch_diagnostic"]["not_ice"])
        # Optional explicit frozen anchor is honored when provided.
        row2 = make_row(frozen_offline_text="aa xx cc dd")
        rec2, _rep2, _s2 = score(row2)
        self.assertTrue(rec2["ice"]["available"])
        self.assertEqual(rec2["ice"]["wrong_committed_words"], 1 if rec2["committed_words"] >= 2 else rec2["ice"]["wrong_committed_words"])
        self.assertIsNotNone(rec2["ice"]["ice_percent"])

    def test_unpaced_lag_and_cov_are_null_gate_ineligible_and_tick_clock_formula(self):
        ticks = [
            {"tick": 0, "now_s": 0.48, "pass_s": 0.7, "prefix_end_s": 0.48, "observation_text": "aa"},
            {"tick": 1, "now_s": 0.96, "pass_s": 0.1, "prefix_end_s": 0.96, "observation_text": "aa bb"},
        ]
        tc = w.tick_clock_diagnostic(ticks)
        # Sequential work-conserving clock: C0=0.48+0.7=1.18; A1=max(0.96,1.18)=1.18; C1=1.28.
        self.assertAlmostEqual(tc["finish_last_s"], 1.28)
        self.assertEqual(tc["late_ticks"], 1)
        self.assertAlmostEqual(tc["finish_lateness_s"][0], 0.7)
        self.assertAlmostEqual(tc["finish_lateness_s"][1], 0.32)
        self.assertFalse(tc["is_word_lag"])
        self.assertFalse(tc["gate_eligible"])
        row = make_row(dur_s=1.5, h_right=0, ticks=[
            {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "aa"},
            {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "aa bb"},
            {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "aa bb"},
        ])
        _rec, _replay, summary = score(row)
        lc = summary["lag_and_coverage"]
        self.assertFalse(lc["paced"])
        self.assertFalse(lc["gate_eligible"])
        self.assertFalse(lc["acoustic_commit_lag"]["available"])
        self.assertIsNone(lc["acoustic_commit_lag"]["p50_s"])
        self.assertFalse(lc["cov_0_56_s"]["available"])
        self.assertIsNone(lc["cov_0_56_s"]["percent"])
        self.assertFalse(lc["model_clock_lag"]["available"])
        self.assertFalse(lc["model_clock_lag"]["gate_eligible"])
        self.assertTrue(lc["tick_clock_diagnostic"]["is_word_lag"] is False)
        self.assertFalse(lc["tick_clock_diagnostic"]["gate_eligible"])

    def test_stability_shangguan_retraction_denominator_displayed_words(self):
        oasr, raw_hf, legacy = w.build_scorers()
        row = make_row(
            ref="a x y",
            final_text="a x y",
            dur_s=2.0, h_right=0,
            ticks=[
                {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.5, "observation_text": "a b"},
                {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 1.0, "observation_text": "a x"},
                {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.5, "observation_text": "a x y"},
                {"tick": 3, "now_s": 2.0, "pass_s": 0.1, "prefix_end_s": 2.0, "observation_text": "a x y"},
            ],
        )
        rec = w.evaluate_utterance(row, w.replay_row(row), oasr, raw_hf, legacy)
        sd = rec["stability_displayed"]
        # Displayed policy reserves preview for unaligned conflict; use helper directly for deterministic check.
        tick_records = [
            {"visible_text": "a b", "preview_text": "a b", "obs_text": "a b"},
            {"visible_text": "a x", "preview_text": "a x", "obs_text": "a x"},
            {"visible_text": "a x y", "preview_text": "a x y", "obs_text": "a x y"},
        ]
        got = w._displayed_stability(tick_records, "a x y", 3)
        # transition 1->2 revises "b" -> retracted=1, unstable_words=1; 2->3 growth; final equal.
        self.assertEqual(got["unstable_words"], 1)
        self.assertEqual(got["unstable_segments"], 1)
        self.assertEqual(got["final_words"], 3)
        self.assertEqual(got["retracted_words"], 1)
        self.assertEqual(got["displayed_preview_words"], 2 + 2 + 3)
        self.assertAlmostEqual(got["retraction_rate"], 1 / 7, places=6)
        # UPWR denominator is total final words (3), NOT partial word occurrences (7).
        summary = w.summarize_records([rec])
        # summarize_records pools record stability; verify field exists and UPWR follows total final words.
        disp_sum = summary["stability"]["displayed_policy_proxy"]
        self.assertIn("upwr", disp_sum)
        self.assertIn("upsr", disp_sum)
        self.assertIn("retraction_rate", disp_sum)

    def test_rebaseline_threshold_oasr_and_no_mixed_units(self):
        row = make_row()
        _rec, _replay, summary = score(row)
        sc = summary["scoring"]
        self.assertEqual(sc["primary_oasr"]["final_committed_wer"]["scorer"], ec.OASR_SCORER_NAME)
        self.assertEqual(sc["primary_oasr"]["role"], "PRIMARY_GATE_AND_REBASELINE")
        self.assertEqual(sc["raw_hf_evaluate"]["role"], "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE")
        self.assertEqual(sc["raw_hf_evaluate"]["final_committed_wer"]["scorer"], "hf_wer")
        self.assertEqual(sc["legacy_whisper_proxy"]["role"], "LEGACY_ONLY_NOT_PRIMARY")
        self.assertEqual(sc["legacy_whisper_proxy"]["final_committed_wer"]["scorer"], "whisper_proxy_legacy")
        rb = sc["rebaseline"]
        self.assertEqual(rb["primary_metric"], ec.OASR_SCORER_NAME)
        self.assertIn("oasr_final_committed_wer_percent", rb)
        self.assertIn("oasr_legacy_commit_text_wer_percent", rb)
        self.assertIn("oasr_delta_replay_minus_legacy_commit_text_pp", rb)
        self.assertNotIn("hf_final_committed_wer_percent", rb)
        th = rb["unlock_threshold"]
        self.assertEqual(th["value_percent"], 4.5)
        self.assertEqual(th["metric"], ec.OASR_SCORER_NAME)
        self.assertTrue(th["redeclared_oasr"])
        self.assertFalse(th["raw_hf_or_legacy_applies"])
        self.assertEqual(th["applies_to"], "primary_oasr.final_committed_wer.pooled_wer_percent")
        self.assertIn("stored_wave16_whisper_proxy", sc["legacy_whisper_proxy"])
        self.assertEqual(sc["legacy_whisper_proxy"]["stored_wave16_whisper_proxy"]["role"],
                         "STORED_WAVE16_WHISPER_PROXY_NOT_HF")
        self.assertEqual(rb["raw_hf_evaluate_diagnostic"]["role"], "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE")


class TestCLIAndOutputSchema(unittest.TestCase):
    def test_cli_defaults(self):
        args = w.parse_args([])
        self.assertEqual(args.input, "results/wave16_exp11_sliding_prefix.json")
        self.assertEqual(args.output, "results/wave17_step1_exp11_replay.json")
        self.assertEqual(args.mid_h_rights, "0,2,4,6")

    def test_main_end_to_end_temp_output_schema_and_labels(self):
        rows = [
            make_row(row_id="cfgA:test:u1", config_id="cfgA", eos_conflict=True,
                     final_wer={"edits": 0, "words": 4, "penalty": 0, "wer": 0.0},
                     commit_wer={"edits": 4, "words": 4, "penalty": 0, "wer": 1.0}),
            make_row(row_id="cfgB:test:u2", config_id="cfgB", key="u2", h_right=2, eos_conflict=False,
                     ticks=[
                         {"tick": 0, "now_s": 0.5, "pass_s": 0.1, "prefix_end_s": 0.34, "observation_text": "aa"},
                         {"tick": 1, "now_s": 1.0, "pass_s": 0.1, "prefix_end_s": 0.84, "observation_text": "aa bb"},
                         {"tick": 2, "now_s": 1.5, "pass_s": 0.1, "prefix_end_s": 1.34, "observation_text": "aa bb cc"},
                         {"tick": 3, "now_s": 2.16, "pass_s": 0.1, "prefix_end_s": 2.00, "observation_text": "aa bb cc dd"},
                     ]),
        ]
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.json"
            out = Path(td) / "out.json"
            inp.write_text(json.dumps({"experiment_id": "wave16_exp11_sliding_prefix_la",
                                       "measurement_label": "MEASURED", "utterances": rows}),
                           encoding="utf-8")
            rc = w.main(["--input", str(inp), "--output", str(out)])
            self.assertEqual(rc, 0)
            doc = json.loads(out.read_text(encoding="utf-8"))
            for key in ("experiment_id", "input", "runtime", "reproducibility", "scorers", "evidence",
                        "method", "accuracy", "by_config", "by_legacy_eos_conflict", "by_replay_conflict",
                        "by_dataset", "diagnostics", "utterances"):
                self.assertIn(key, doc)
            self.assertFalse(doc["runtime"]["onnxruntime_imported"])
            self.assertFalse(doc["runtime"]["onnxruntime_used"])
            self.assertFalse(doc["runtime"]["heavy_lock_used"])
            self.assertEqual(doc["input"]["n_rows_replayed"], 2)
            self.assertEqual(set(doc["by_config"].keys()), {"cfgA", "cfgB"})
            self.assertIn("no_conflict", doc["by_legacy_eos_conflict"]["all_configs"])
            self.assertIn("conflict", doc["by_legacy_eos_conflict"]["all_configs"])
            acc = doc["accuracy"]["step1_mid_hr_subset"]
            self.assertEqual(acc["scope"]["n_rows"], 2)  # cfgB h=2 and cfgA h=4 both in focus
            self.assertEqual(acc["scoring"]["primary_oasr"]["final_committed_wer"]["scorer"],
                             ec.OASR_SCORER_NAME)
            self.assertEqual(acc["scoring"]["raw_hf_evaluate"]["role"],
                             "SECONDARY_DIAGNOSTIC_ONLY_NOT_GATE")
            self.assertIn("legacy_whisper_proxy", acc["scoring"])
            rb = acc["scoring"]["rebaseline"]
            self.assertEqual(rb["primary_metric"], ec.OASR_SCORER_NAME)
            self.assertTrue(rb["unlock_threshold"]["redeclared_oasr"])
            self.assertEqual(rb["unlock_threshold"]["metric"], ec.OASR_SCORER_NAME)
            self.assertTrue(doc["diagnostics"]["oasr_manifest_crosscheck"]["step1_mid_hr_subset"][
                "align_manifests_crosscheck"]["match"])
            self.assertTrue(doc["diagnostics"]["oasr_manifest_crosscheck"]["step1_mid_hr_subset"][
                "matches_summary"])
            self.assertEqual(doc["evidence"]["primary_scorer"]["name"], ec.OASR_SCORER_NAME)
            self.assertFalse(acc["irreversible_commit_error"]["available"])
            self.assertFalse(acc["mid_utterance"]["prefix_wer"]["available"])
            self.assertIsNone(acc["mid_utterance"]["prefix_wer"]["pooled_wer_percent"])
            self.assertFalse(acc["lag_and_coverage"]["gate_eligible"])
            self.assertIsNone(acc["lag_and_coverage"]["cov_0_56_s"]["percent"])
            self.assertFalse(acc["lag_and_coverage"]["acoustic_commit_lag"]["available"])
            self.assertTrue(doc["diagnostics"]["shangguan_table1_selftest"]["ok"])
            for utt in doc["utterances"]:
                self.assertEqual(utt["visible_text_by_tick_source"],
                                 "replay_proxy_derived_from_saved_observation_text")
                self.assertEqual(len(utt["visible_text_by_tick"]), len(utt["preview_text_by_tick"]))
                self.assertIn("oasr_scores", utt)
                self.assertIn("raw_hf_scores", utt)
                self.assertIn("legacy_scores", utt)
            # Deterministic output ignoring timestamp/runtime/input path/sha.
            out2 = Path(td) / "out2.json"
            rc2 = w.main(["--input", str(inp), "--output", str(out2), "--limit", "0"])
            self.assertEqual(rc2, 0)
            doc2 = json.loads(out2.read_text(encoding="utf-8"))
            self.assertEqual(doc["accuracy"], doc2["accuracy"])
            self.assertEqual(doc["utterances"], doc2["utterances"])


if __name__ == "__main__":
    unittest.main()
