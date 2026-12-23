"""Pure unit tests for Exp 1C LocalAgreement/progressive commit (no ORT, files, or audio)."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream.local_agreement import (  # noqa: E402
    LocalAgreementPolicy,
    SpeculativeToken,
    SpineConflictError,
    fold_committed_spine,
    pieces_to_text,
    tokens_to_text,
)


def tok(token: int, piece: str, frame: int, horizon: int = 6) -> dict:
    """Exp 1A/1B-shaped token record."""
    return {
        "token": token,
        "piece": piece,
        "frame": frame,
        "local_j": frame,
        "horizon": horizon,
    }


def stream(*items: tuple[int, str], start_frame: int = 0) -> list[dict]:
    return [tok(token, piece, start_frame + index) for index, (token, piece) in enumerate(items)]


A = (1, "▁a")
B = (2, "▁b")
C = (3, "▁c")
X = (9, "▁x")
Y = (10, "▁y")
Z = (11, "▁z")


class TestSentencePieceAndFold(unittest.TestCase):
    def test_sentencepiece_join_matches_frost_decoder_rule(self):
        self.assertEqual(pieces_to_text(["▁hello", "▁world", "!"]), "hello world!")
        self.assertEqual(pieces_to_text(["▁", "leading", "▁", "trailing", "▁"]), "leading trailing")
        self.assertEqual(pieces_to_text([]), "")
        self.assertEqual(tokens_to_text([{"token_id": 1, "text": "▁hello"}, {"token": 2, "piece": "▁world"}]),
                         "hello world")

    def test_spine_fold_is_bit_exact_passthrough_and_does_not_mutate_inputs(self):
        first = stream(A, B)
        second = stream(C, start_frame=2)
        initial = [tok(99, "▁start", 0)]
        chunks = [
            {"kind": "commit", "tokens": first, "wall_ms": 12.5},
            {"kind": "eos_tail", "tokens": second, "wall_ms": 3.5},
        ]
        before = copy.deepcopy(chunks)
        initial_before = copy.deepcopy(initial)
        folded = fold_committed_spine(chunks, initial=initial)
        self.assertEqual(chunks, before)
        self.assertEqual(initial, initial_before)
        self.assertEqual(folded, initial + first + second)
        self.assertIs(folded[1], first[0])
        self.assertIs(folded[2], first[1])
        self.assertIs(folded[3], second[0])
        self.assertEqual(folded[0]["local_j"], initial_before[0]["local_j"])
        self.assertEqual(pieces_to_text(record["piece"] for record in folded[1:]), "a b c")

    def test_spine_fold_rejects_provisional_chunks(self):
        with self.assertRaises(ValueError):
            fold_committed_spine([{"kind": "steady_probe", "tokens": stream(A)}])


class TestProgressiveAgreement(unittest.TestCase):
    def test_la2_commits_only_after_two_identical_ticks(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=0)
        first = policy.observe_provisional(stream(A, B), tick=0)
        self.assertEqual(first["new_committed"], 0)
        self.assertEqual(first["committed_text"], "")
        self.assertEqual(first["text"], "a b")
        second = policy.observe_provisional(stream(A, B), tick=1)
        self.assertEqual(second["new_committed"], 2)
        self.assertEqual(second["committed_text"], "a b")
        self.assertEqual(second["preview_text"], "")
        self.assertEqual(second["text"], "a b")
        self.assertFalse(second["rewritten"])
        self.assertEqual(second["counters"]["commits"], 1)
        self.assertEqual(second["counters"]["agreement_commits"], 1)
        self.assertEqual(second["counters"]["committed_chars"], 3)
        self.assertEqual(second["counters"]["preview_chars"], 0)

    def test_trailing_holdback_delays_rightmost_token(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=1)
        policy.observe_provisional(stream(A, B), tick=0)
        second = policy.observe_provisional(stream(A, B, C), tick=1)
        self.assertEqual(second["committed_text"], "a")
        self.assertEqual(second["preview_text"], "b c")
        self.assertEqual(second["text"], "a b c")
        third = policy.observe_provisional(stream(A, B, C), tick=2)
        self.assertEqual(third["committed_text"], "a b")
        self.assertEqual(third["preview_text"], "c")
        fourth = policy.observe_provisional(stream(A, B, C, X), tick=3)
        self.assertEqual(fourth["committed_text"], "a b")
        self.assertEqual(fourth["preview_text"], "c x")
        fifth = policy.observe_provisional(stream(A, B, C, X), tick=4)
        self.assertEqual(fifth["committed_text"], "a b c")
        self.assertEqual(fifth["preview_text"], "x")

    def test_la3_requires_three_consecutive_ticks(self):
        policy = LocalAgreementPolicy(k=3, holdback_tokens=0)
        self.assertEqual(policy.observe_provisional(stream(A, B), tick=0)["new_committed"], 0)
        self.assertEqual(policy.observe_provisional(stream(A, B), tick=1)["new_committed"], 0)
        self.assertEqual(policy.observe_provisional(stream(A, B), tick=2)["new_committed"], 2)
        self.assertEqual(policy.committed_text, "a b")

    def test_disagreement_does_not_commit_and_counts_failure(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=0)
        policy.observe_provisional(stream(A, B), tick=0)
        result = policy.observe_provisional(stream(X, B), tick=1)
        self.assertEqual(result["committed_text"], "")
        self.assertEqual(result["new_committed"], 0)
        self.assertEqual(result["counters"]["agreement_failures"], 1)

    def test_tick_gap_breaks_agreement_adjacency(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=0)
        policy.observe_provisional(stream(A), tick=0)
        self.assertEqual(policy.observe_provisional(stream(A), tick=2)["new_committed"], 0)
        self.assertEqual(policy.observe_provisional(stream(A), tick=3)["new_committed"], 1)

    def test_empty_spine_chunk_also_breaks_agreement_adjacency(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=0)
        policy.observe_provisional(stream(A), tick=0)
        policy.commit_spine([], tick=1)
        self.assertEqual(policy.observe_provisional(stream(A), tick=2)["new_committed"], 0)
        self.assertEqual(policy.observe_provisional(stream(A), tick=3)["new_committed"], 1)


class TestAntiFlicker(unittest.TestCase):
    def test_preview_appends_are_not_rewrites(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=99)
        first = policy.observe_provisional(stream(A), tick=0)
        second = policy.observe_provisional(stream(A, B), tick=1)
        self.assertFalse(first["rewritten"])
        self.assertFalse(second["rewritten"])
        self.assertEqual(second["text"], "a b")
        self.assertEqual(second["counters"]["rewrites"], 0)
        self.assertEqual(second["counters"]["suppressed_rewrites"], 0)

    def test_minimum_stability_debounces_replacement(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=99, min_stable_ticks=2)
        policy.observe_provisional(stream(A, B), tick=0)
        held = policy.observe_provisional(stream(A, X), tick=1)
        self.assertTrue(held["suppressed_rewrite"])
        self.assertEqual(held["text"], "a b")
        self.assertEqual(held["counters"]["rewrites"], 0)
        shown = policy.observe_provisional(stream(A, X), tick=2)
        self.assertTrue(shown["rewritten"])
        self.assertEqual(shown["text"], "a x")
        self.assertEqual(shown["counters"]["rewrites"], 1)

    def test_alternating_candidates_never_pass_stability_debounce(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=99, min_stable_ticks=2)
        policy.observe_provisional(stream(A, B), tick=0)
        for tick, replacement in enumerate((X, Y, X, Y), start=1):
            result = policy.observe_provisional(stream(A, replacement), tick=tick)
            self.assertTrue(result["suppressed_rewrite"])
            self.assertEqual(result["text"], "a b")
        self.assertEqual(policy.counters["rewrites"], 0)
        self.assertEqual(policy.counters["suppressed_rewrites"], 4)

    def test_per_token_rewrite_budget_and_window_expiry(self):
        policy = LocalAgreementPolicy(
            k=1, holdback_tokens=99, min_stable_ticks=1,
            max_rewrites=1, max_window_rewrites=10, rewrite_window_ticks=8,
        )
        policy.observe_provisional(stream(A, B), tick=0)
        self.assertTrue(policy.observe_provisional(stream(A, X), tick=1)["rewritten"])
        blocked = policy.observe_provisional(stream(A, Y), tick=2)
        self.assertTrue(blocked["suppressed_rewrite"])
        self.assertEqual(blocked["text"], "a x")
        self.assertEqual(policy.counters["rewrites"], 1)
        # At tick 10 the tick-1 event is outside the trailing eight-tick window.
        allowed = policy.observe_provisional(stream(A, Y), tick=10)
        self.assertTrue(allowed["rewritten"])
        self.assertEqual(allowed["text"], "a y")
        self.assertEqual(allowed["counters"]["rewrites"], 2)

    def test_whole_window_budget_covers_different_token_slots(self):
        policy = LocalAgreementPolicy(
            k=1, holdback_tokens=99, min_stable_ticks=1,
            max_rewrites=5, max_window_rewrites=1, rewrite_window_ticks=8,
        )
        policy.observe_provisional(stream(A, B), tick=0)
        # Replace the second slot first.
        changed = [tok(1, "▁a", 0), tok(9, "▁x", 1)]
        self.assertTrue(policy.observe_provisional(changed, tick=1)["rewritten"])
        # A different slot is still blocked by the one-rewrite whole-window budget.
        changed_again = [tok(11, "▁z", 0), tok(9, "▁x", 1)]
        self.assertTrue(policy.observe_provisional(changed_again, tick=2)["suppressed_rewrite"])
        self.assertEqual(policy.text, "a x")
        self.assertTrue(policy.observe_provisional(changed_again, tick=10)["rewritten"])
        self.assertEqual(policy.text, "z x")

    def test_deletion_is_also_debounced(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=99, min_stable_ticks=2)
        policy.observe_provisional(stream(A, B), tick=0)
        self.assertEqual(policy.observe_provisional(stream(A), tick=1)["text"], "a b")
        result = policy.observe_provisional(stream(A), tick=2)
        self.assertTrue(result["rewritten"])
        self.assertEqual(result["text"], "a")


class TestNoUncommitAndSpine(unittest.TestCase):
    def test_conflicting_provisional_never_uncommits_text(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=0)
        policy.observe_provisional(stream(A, B), tick=0)
        committed_before = policy.committed_tokens
        counters_before = policy.counters
        result = policy.observe_provisional(stream(A, X), tick=1)
        self.assertTrue(result["agreement_failure"])
        self.assertEqual(policy.committed_tokens, committed_before)
        self.assertEqual(policy.committed_text, "a b")
        self.assertEqual(policy.text, "a b")
        self.assertEqual(policy.counters["rewrites"], counters_before["rewrites"])
        self.assertEqual(policy.counters["agreement_failures"], 1)

    def test_conflicting_spine_raises_without_mutating_state_or_consuming_tick(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=0)
        policy.observe_provisional(stream(A, B), tick=0)
        before = policy.counters
        with self.assertRaises(SpineConflictError):
            policy.commit_spine(stream(A, X), tick=1)
        self.assertEqual(policy.committed_text, "a b")
        self.assertEqual(policy.text, "a b")
        self.assertEqual(policy.counters, before)
        # The failed operation did not consume tick 1; a matching confirmation can use it.
        confirmed = policy.commit_spine(stream(A, B), tick=1)
        self.assertEqual(confirmed["text"], "a b")
        self.assertEqual(confirmed["new_committed"], 0)

    def test_spine_confirms_agreement_tokens_without_duplication(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=0)
        policy.observe_provisional(stream(A, B), tick=0)
        confirmed = policy.commit_spine(stream(A), tick=1)
        self.assertEqual(confirmed["text"], "a b")
        self.assertEqual(confirmed["new_committed"], 0)
        self.assertEqual(policy.spine_token_count, 1)
        extended = policy.commit_spine(stream(B, C, start_frame=1), tick=2)
        self.assertEqual(extended["new_committed"], 1)
        self.assertEqual(extended["committed_text"], "a b c")
        self.assertEqual(extended["text"], "a b c")
        self.assertEqual(policy.spine_token_count, 3)
        self.assertFalse(extended["rewritten"])

    def test_authoritative_spine_correction_cannot_be_blocked_by_preview_budget(self):
        policy = LocalAgreementPolicy(
            k=1, holdback_tokens=99, min_stable_ticks=3,
            max_rewrites=0, max_window_rewrites=0,
        )
        policy.observe_provisional(stream(A, X), tick=0)
        result = policy.commit_spine(stream(A, B), tick=1)
        self.assertTrue(result["rewritten"])
        self.assertEqual(result["committed_text"], "a b")
        self.assertEqual(result["preview_text"], "")
        self.assertEqual(result["text"], "a b")
        self.assertEqual(result["counters"]["rewrites"], 1)


class TestAdapterResetAndValidation(unittest.TestCase):
    def test_exp1b_record_adapter_and_frame_normalization(self):
        policy = LocalAgreementPolicy(k=1, holdback_tokens=0)
        probe = {
            "kind": "steady_probe", "spine_s": 16,
            "tokens": [{"token": 1, "piece": "▁a", "local_j": 2, "horizon": 6}],
        }
        preview = policy.update(probe)
        self.assertEqual(preview["committed_text"], "a")
        normalized = preview["committed_tokens"][0]
        self.assertEqual(normalized.frame, 18)
        self.assertEqual(normalized.local_j, 2)
        self.assertEqual(normalized.horizon, 6)
        self.assertEqual(normalized.tick, 0)
        committed = policy.update({"kind": "commit", "chunk": 4, "tokens": stream(A, start_frame=18)})
        self.assertEqual(committed["new_committed"], 0)
        self.assertEqual(committed["text"], "a")
        self.assertEqual(committed["counters"]["spine_commits"], 1)

    def test_reset_cleans_text_history_counters_and_utterance(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=0, utterance_id="u1")
        policy.observe_provisional(stream(A), tick=0)
        policy.observe_provisional(stream(A), tick=1)
        self.assertEqual(policy.committed_text, "a")
        policy.reset("u2")
        self.assertEqual(policy.utterance_id, "u2")
        self.assertEqual(policy.text, "")
        self.assertEqual(policy.committed_tokens, ())
        self.assertEqual(policy.preview_tokens, ())
        self.assertEqual(policy.spine_token_count, 0)
        self.assertEqual(policy.counters, {
            "commits": 0, "rewrites": 0, "preview_chars": 0, "committed_chars": 0,
            "agreement_failures": 0, "suppressed_rewrites": 0, "agreement_commits": 0,
            "spine_commits": 0, "committed_tokens": 0,
        })
        # Old history cannot contribute to the new utterance's LA-2.
        fresh = policy.observe_provisional(stream(B))
        self.assertEqual(fresh["tick"], 0)
        self.assertEqual(fresh["new_committed"], 0)
        self.assertEqual(policy.k, 2)

    def test_dataclass_input_and_equality_ignore_tick_for_agreement(self):
        policy = LocalAgreementPolicy(k=2, holdback_tokens=0)
        policy.observe_provisional([SpeculativeToken(1, "▁a", frame=4, horizon=6)], tick=0)
        result = policy.observe_provisional([SpeculativeToken(1, "▁a", frame=4, horizon=10)], tick=1)
        self.assertEqual(result["new_committed"], 1)
        self.assertEqual(result["committed_text"], "a")
        self.assertEqual(result["committed_tokens"][0].horizon, 10)

    def test_parameter_and_tick_validation(self):
        bad_kwargs = (
            {"k": 0}, {"holdback_tokens": -1}, {"min_stable_ticks": 0},
            {"max_rewrites": -1}, {"max_window_rewrites": -1}, {"rewrite_window_ticks": 0},
        )
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LocalAgreementPolicy(**kwargs)
        policy = LocalAgreementPolicy()
        policy.observe_provisional(stream(A), tick=2)
        with self.assertRaises(ValueError):
            policy.observe_provisional(stream(A), tick=2)
        with self.assertRaises(ValueError):
            policy.observe_provisional(stream(A), tick=1)
        with self.assertRaises(ValueError):
            policy.observe_provisional(stream(A), tick=-1)


if __name__ == "__main__":
    unittest.main()
