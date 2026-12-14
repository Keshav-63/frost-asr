import unittest

from frost.vad_engine import append_segment_text, common_prefix_len, token_word_spans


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


class TestTokenWordSpans(unittest.TestCase):
    def test_space_tokens_group_into_words_with_ends(self):
        toks = [" This", " one", " b", "ra", "nd", " is"]
        tss = [0.24, 0.32, 0.56, 0.64, 0.80, 0.96]
        words = token_word_spans(toks, tss, lo_samp=16000)
        self.assertEqual([w["text"] for w in words], ["This", "one", "brand", "is"])
        # word end = last token start + 0.08 frame, absolute samples
        self.assertEqual(words[0]["end_samp"], 16000 + int(round((0.24 + 0.08) * 16000)))
        self.assertEqual(words[2]["tok0"], 2)
        self.assertEqual(words[2]["tok1"], 5)
        # token-join of a suffix reproduces decode text exactly
        self.assertEqual("".join(toks[words[2]["tok0"]:]).strip(), "brand is")

    def test_underscore_tokens(self):
        toks = ["▁hello", "▁world"]
        words = token_word_spans(toks, [0.0, 0.08], lo_samp=0)
        self.assertEqual([w["text"] for w in words], ["hello", "world"])

    def test_common_prefix_len(self):
        self.assertEqual(common_prefix_len(["a", "b", "c"], ["a", "x", "c"]), 1)
        self.assertEqual(common_prefix_len([], ["a"]), 0)
        self.assertEqual(common_prefix_len(["a"], ["a"]), 1)


if __name__ == "__main__":
    unittest.main()
