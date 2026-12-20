import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.view.itn import itn_view, finance_acronym_view


class TestITN(unittest.TestCase):
    def test_number_words(self):
        self.assertEqual(itn_view("sixty five inch"), "65-inch")
        self.assertEqual(itn_view("three gb of storage"), "3-GB of storage")
        self.assertEqual(itn_view("fifty watt speakers"), "50-watt speakers")
        self.assertEqual(itn_view("one hundred and twenty kg"), "120-kg")

    def test_passthrough(self):
        self.assertEqual(itn_view("hello world"), "hello world")
        self.assertEqual(itn_view("word"), "word")  # not a unit/number

    def test_finance_acronym_view_allowlist(self):
        self.assertEqual(finance_acronym_view("P and L was strong, Q and A later."),
                         "P&L was strong, Q&A later.")
        self.assertEqual(finance_acronym_view("R and D, M and A, S and P"), "R&D, M&A, S&P")
        self.assertEqual(finance_acronym_view("AT and T and sg and a"), "AT&T and SG&A")
        # no generic single-letter joining; ordinary text untouched
        for s in ("I and I", "a and b", "cat and dog", "Q and X", "hello world", "ebitda"):
            self.assertEqual(finance_acronym_view(s), s, s)

    def test_committed_unchanged_by_view(self):
        # view is a pure function; original string untouched by construction
        src = "sixty five inch TV"
        _ = itn_view(src)
        self.assertEqual(src, "sixty five inch TV")


if __name__ == "__main__":
    unittest.main()
