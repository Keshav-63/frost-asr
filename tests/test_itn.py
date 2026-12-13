import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frost.view.itn import itn_view


class TestITN(unittest.TestCase):
    def test_number_words(self):
        self.assertEqual(itn_view("sixty five inch"), "65-inch")
        self.assertEqual(itn_view("three gb of storage"), "3-GB of storage")
        self.assertEqual(itn_view("fifty watt speakers"), "50-watt speakers")
        self.assertEqual(itn_view("one hundred and twenty kg"), "120-kg")

    def test_passthrough(self):
        self.assertEqual(itn_view("hello world"), "hello world")
        self.assertEqual(itn_view("word"), "word")  # not a unit/number

    def test_committed_unchanged_by_view(self):
        # view is a pure function; original string untouched by construction
        src = "sixty five inch TV"
        _ = itn_view(src)
        self.assertEqual(src, "sixty five inch TV")


if __name__ == "__main__":
    unittest.main()
