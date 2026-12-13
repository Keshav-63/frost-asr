import unittest

from frost.vad_engine import append_segment_text


class TestAppendSegmentText(unittest.TestCase):
    def test_first_segment(self):
        full, delta = append_segment_text("", "नमस्ते दुनिया")
        self.assertEqual(full, "नमस्ते दुनिया")
        self.assertEqual(delta, "नमस्ते दुनिया")

    def test_appends_with_single_space_and_keeps_prefix(self):
        full, delta = append_segment_text("नमस्ते", "दुनिया")
        self.assertEqual(full, "नमस्ते दुनिया")
        self.assertEqual(delta, " दुनिया")
        self.assertTrue(full.startswith("नमस्ते"))  # committed prefix immutable

    def test_empty_segment_is_noop(self):
        full, delta = append_segment_text("abc", "  ")
        self.assertEqual(full, "abc")
        self.assertEqual(delta, "")

    def test_whitespace_stripped_from_segment(self):
        full, _ = append_segment_text("abc", "  def  ")
        self.assertEqual(full, "abc def")


if __name__ == "__main__":
    unittest.main()
