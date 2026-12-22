import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.view.itn import itn_view, finance_acronym_view, ticker_consensus_view, chunk_boundary_view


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

    def test_ticker_consensus_view(self):
        # strict ALL-CAPS component consensus: rare 1-edit variants -> unique majority spelling
        texts = ["HDDIN had demand. HDDIN grew.", "The total HDDN had profit. HDD and heads grew. HDD volume rose. HDD again."]
        self.assertEqual(ticker_consensus_view(texts),
                         ["HDD had demand. HDD grew.", "The total HDD had profit. HDD and heads grew. HDD volume rose. HDD again."])
        # tied components are skipped; mixed-case/ordinary words untouched; inputs unchanged
        tied = ["CEO said CFO agreed.", "CEO and CFO met."]
        self.assertEqual(ticker_consensus_view(tied), tied)
        mixed = ["Hddin had demand. Hdd grew."]
        self.assertEqual(ticker_consensus_view(mixed), mixed)
        self.assertEqual(ticker_consensus_view([]), [])
        src = ["HDDIN had demand.", "HDD grew. HDD volume."]
        _ = ticker_consensus_view(src)
        self.assertEqual(src, ["HDDIN had demand.", "HDD grew. HDD volume."])

    def test_chunk_boundary_view(self):
        # decimal split across chunks: "four points." + "zero billion" -> "four point" + ...
        src = ["... total debt of four points.", "zero billion pesos. Consequently ..."]
        self.assertEqual(chunk_boundary_view(src),
                         ["... total debt of four point", "zero billion pesos. Consequently ..."])
        # no number-word continuation / single text -> unchanged
        self.assertEqual(chunk_boundary_view(["four points.", "showed growth."]),
                         ["four points.", "showed growth."])
        self.assertEqual(chunk_boundary_view(["four points."]), ["four points."])
        self.assertEqual(chunk_boundary_view([]), [])

    def test_committed_unchanged_by_view(self):
        # view is a pure function; original string untouched by construction
        src = "sixty five inch TV"
        _ = itn_view(src)
        self.assertEqual(src, "sixty five inch TV")


if __name__ == "__main__":
    unittest.main()
