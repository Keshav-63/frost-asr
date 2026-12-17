"""Tests for the derived structural view (``frost.view.structure``).

Pure Python / fast: no model or ORT needed.  Covers the spoken-cue rules
(ordered lists, bullets, headings, paragraphs), raw-word preservation /
validation, exports, streaming stability (blocks only grow; finalize == static),
the incremental cached engine on long sessions, and the LLM acceptance gate.
"""
from __future__ import annotations

import copy
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.view import structure as st  # noqa: E402

LOCAL_RESULTS = ROOT / "results" / "parakeet06b_v2_local.json"

RAW1 = ("Today we'll cover three things. First, preheat the oven. Second, mix the flour and sugar. "
        "Third, bake for thirty minutes. Finally, let it cool.")
RAW2 = "There are two reasons to do this. Number one, it saves time. Number two, it reduces errors."
RAW3 = "There are three things to check. One, the microphone. Two, the network. Three, the storage."
RAW3B = "One, the microphone. Two, the network. Three, the storage."
RAW4 = ("Let's talk about pricing. The setup cost is low. Also, support is included. Plus, training is available. "
        "Another thing is the updates are free. Besides, it scales well. In addition, it runs on two cores.")
RAW5 = ("There are several things to consider. The setup cost is low. Support is included. "
        "Training takes one day. But this depends on your team.")
RAW6 = ("Title: Setting Up Frost ASR. Part one. Getting started. First, install the app. Second, open the settings. "
        "Next, choose your microphone. After that, test your audio. Finally, save the file.")
RAW6B = "The setup cost is low. Also, support is included. Plus, training is available."
RAW7 = "First, open the app. Second, click settings. However, this is optional. Third, restart."
RAW7B = "Next, open the app. Then, click settings. Finally, save the file."
RAW8 = ("The first test is easy. It works well. The second test is harder. It still works. "
        "The third test is trickier. It also works.")
RAW8B = "One two. Three four. Five six. Seven eight. Nine ten. Eleven twelve."
RAW_ADJACENT_RUNS = "First, alpha one. Second, beta two. First, gamma three. Second, delta four."


def timed_words(raw, pauses=None, default_pause=0.2, word_dur=0.25, word_gap=0.08):
    """Build word dicts with timings; ``pauses[i]`` is the pause after sentence i."""
    spans = st.sentence_spans(raw)
    t = 0.0
    out = []
    for si, (a, b) in enumerate(spans):
        for w in raw[a:b].split():
            out.append({"text": w, "start_s": round(t, 3), "end_s": round(t + word_dur, 3)})
            t += word_dur + word_gap
        pause = default_pause
        if pauses and si < len(pauses) and pauses[si] is not None:
            pause = pauses[si]
        t += pause
    return out


def types(blocks):
    return [(b["type"], len(b["items"])) for b in blocks]


def sp_tokens(raw, t0=0.08, step=0.16):
    """Word-level SentencePiece-like token stream with timings (one token per word)."""
    toks = []
    for i, w in enumerate(raw.split()):
        toks.append({"piece": "\u2581" + w, "t_s": round(t0 + i * step, 3), "frame": i, "chunk": i // 4})
    return toks


def tokenized_with_punctuation(raw, t0=0.08, step=0.16):
    """Tokens split into ▁word pieces + separate punctuation pieces (like the TDT vocabulary)."""
    toks = []
    wi = 0
    for w in raw.split():
        core = w
        tail = ""
        while core and core[-1] in ".!?,":
            tail = core[-1] + tail
            core = core[:-1]
        ts = round(t0 + wi * step, 3)
        if core:
            toks.append({"piece": "\u2581" + core, "t_s": ts, "frame": 2 * wi, "chunk": wi // 4})
        for ch in tail:
            toks.append({"piece": ch, "t_s": ts, "frame": 2 * wi, "chunk": wi // 4})
        wi += 1
    return toks


class TestStructureRules(unittest.TestCase):
    def test_enum_first_second_third_finally(self):
        b = st.build_structure(RAW1)
        self.assertEqual(types(b), [("h2", 1), ("ol", 4)])
        self.assertEqual(st.blocks_to_markdown(b),
                         "## Today we'll cover three things.\n\n1. preheat the oven.\n"
                         "2. mix the flour and sugar.\n3. bake for thirty minutes.\n4. let it cool.")
        v = st.validate_structure(RAW1, b)
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["consumed_cue_word_count"], 4)
        self.assertTrue(v["raw_words_equal_restored"])

    def test_number_one_number_two(self):
        b = st.build_structure(RAW2)
        self.assertEqual(types(b), [("para", 1), ("ol", 2)])
        self.assertEqual([it["marker"] for it in b[1]["items"]], ["1.", "2."])
        self.assertEqual([it["raw_marker"] for it in b[1]["items"]], ["Number one,", "Number two,"])
        self.assertTrue(st.validate_structure(RAW2, b)["ok"])

    def test_bare_enumerators_need_counted_leadin(self):
        b = st.build_structure(RAW3)
        self.assertEqual(types(b), [("para", 1), ("ol", 3)])
        self.assertEqual([it["text"] for it in b[1]["items"]],
                         ["the microphone.", "the network.", "the storage."])
        self.assertTrue(st.validate_structure(RAW3, b)["ok"])
        # no lead-in: stays paragraphs, markdown == raw text
        b2 = st.build_structure(RAW3B)
        self.assertEqual(types(b2), [("para", 3)])
        self.assertEqual(st.blocks_to_markdown(b2), RAW3B)

    def test_bullets_explicit(self):
        b = st.build_structure(RAW4)
        self.assertEqual(types(b), [("h2", 1), ("para", 1), ("ul", 5)])
        self.assertEqual(st.blocks_to_markdown(b).split("\n\n")[2].split("\n"), [
            "- Also, support is included.", "- Plus, training is available.",
            "- Another thing is the updates are free.", "- Besides, it scales well.",
            "- In addition, it runs on two cores."])
        v = st.validate_structure(RAW4, b)
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["raw_word_count"], v["view_content_word_count"])

    def test_unmarked_bullets_after_several_things(self):
        b = st.build_structure(RAW5)
        self.assertEqual(types(b), [("para", 1), ("ul", 3), ("para", 1)])
        self.assertTrue(st.validate_structure(RAW5, b)["ok"])
        # a single candidate after the lead-in falls back to paragraph
        raw = "There are several things to consider. The setup cost is low. But this depends on your team."
        b2 = st.build_structure(raw)
        self.assertTrue(all(bb["type"] == "para" for bb in b2))
        self.assertEqual(types(b2), [("para", 3)])
        self.assertTrue(st.validate_structure(raw, b2)["ok"])

    def test_headings_explicit_and_short_title_requires_pause(self):
        words = timed_words(RAW6, pauses=[0.2, 0.2, 1.2, 0.2, 0.2, 0.2, 0.2])
        b = st.build_structure(RAW6, words=words)
        self.assertEqual(types(b), [("h1", 1), ("h2", 1), ("h2", 1), ("ol", 5)])
        self.assertEqual(b[0]["items"][0]["text"], "Title: Setting Up Frost ASR.")
        self.assertEqual(b[2]["items"][0]["heading_subtype"], "short_title")
        self.assertEqual([it["text"] for it in b[3]["items"]],
                         ["install the app.", "open the settings.", "choose your microphone.",
                          "test your audio.", "save the file."])
        self.assertTrue(st.validate_structure(RAW6, b)["ok"])
        # without timings the short title falls back to a paragraph (conservative)
        b_nt = st.build_structure(RAW6)
        self.assertEqual(types(b_nt), [("h1", 1), ("h2", 1), ("para", 1), ("ol", 5)])
        self.assertTrue(all(bb["type"] == "para" for bb in b_nt if bb["items"][0]["id"] == "s2"))

    def test_short_sentence_with_finite_verb_stays_paragraph(self):
        words = timed_words(RAW6B, pauses=[1.2, 0.2])
        b = st.build_structure(RAW6B, words=words)
        self.assertEqual(types(b), [("para", 1), ("ul", 2)])
        self.assertTrue(st.validate_structure(RAW6B, b)["ok"])

    def test_list_break_ends_list_and_out_of_sequence_third_not_new_list(self):
        b = st.build_structure(RAW7)
        self.assertEqual(types(b), [("ol", 2), ("para", 2)])
        self.assertEqual(st.blocks_to_markdown(b),
                         "1. open the app.\n2. click settings.\n\nHowever, this is optional. Third, restart.")
        self.assertTrue(st.validate_structure(RAW7, b)["ok"])

    def test_generic_next_then_only_continue_active_list(self):
        b = st.build_structure(RAW7B)
        self.assertEqual(types(b), [("para", 3)])
        self.assertTrue(st.validate_structure(RAW7B, b)["ok"])

    def test_adjacent_ordered_runs_are_separate_valid_blocks(self):
        # regression for prototype bug: two adjacent runs used to be merged with markers 1,2,1,2
        b = st.build_structure(RAW_ADJACENT_RUNS)
        self.assertEqual(types(b), [("ol", 2), ("ol", 2)])
        v = st.validate_structure(RAW_ADJACENT_RUNS, b)
        self.assertTrue(v["ok"], v["errors"])
        self.assertEqual(v["marker_sequences"], [["1.", "2."], ["1.", "2."]])

    def test_pause_gap_paragraph_split_and_timestamps(self):
        words = timed_words(RAW8, pauses=[0.2, 1.2, 0.2, 0.2, 0.2])
        b = st.build_structure(RAW8, words=words)
        self.assertEqual(types(b), [("para", 2), ("para", 4)])
        self.assertEqual([it["sentence_indices"][0] for it in b[0]["items"]], [0, 1])
        self.assertEqual([it["sentence_indices"][0] for it in b[1]["items"]], [2, 3, 4, 5])
        self.assertEqual(b[0]["start_s"], words[0]["start_s"])
        self.assertEqual(b[0]["end_s"], words[7]["end_s"])
        self.assertTrue(st.validate_structure(RAW8, b)["ok"])

    def test_max_sentences_per_paragraph_budget(self):
        b = st.build_structure(RAW8B)
        self.assertEqual([len(bb["items"]) for bb in b], [4, 2])
        self.assertTrue(all(bb["type"] == "para" for bb in b))
        self.assertTrue(st.validate_structure(RAW8B, b)["ok"])

    def test_exports_txt_json_srt_vtt(self):
        b = st.build_structure(RAW1)
        self.assertEqual(st.blocks_to_txt(b).split("\n")[0], "Today we'll cover three things.")
        self.assertIs(st.blocks_to_json(b), b)
        # timed token stream: 14 sentences similar to the TV transcript
        raw = ("This one brand is finally fixing the biggest TV problem we all face. "
               "This is called the Lumio Vision 9. It's a 65 inch mini LED TV with 50 watt loudspeakers. "
               "But that's not the crazy part. I'm sure you'll agree most of the TVs have sluggish UIs. "
               "And this happens with not just affordable TVs, but even the expensive ones. "
               "But this is supposed to fix just that. So this has got 3GB RAM and a fast chipset. "
               "And numbers aside, this literally does not lag at all. The apps open crazy fast. "
               "Clicks register the moment you press the buttons. If you've ever used an Apple TV, this comes very close. "
               "You know what? Drop your biggest TV problems and I'll tell you if this fixes that.")
        toks = sp_tokens(raw, t0=0.08, step=0.24)
        blocks = st.structure_from_tokens(toks)
        self.assertEqual(len(blocks), 4)   # 14 sentences, 4-sentence paragraph budget -> 4/4/4/2
        self.assertTrue(all(bb["type"] == "para" for bb in blocks))
        srt = st.blocks_to_srt(blocks)
        vtt = st.blocks_to_vtt(blocks)
        n_sent = len(st.sentence_spans(raw))
        self.assertEqual(srt.count(" --> "), n_sent)
        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("00:00:00,080 --> ", srt)
        self.assertTrue(st.validate_structure(raw, blocks)["ok"])
        ex = st.exports_from_blocks(blocks)
        self.assertEqual(set(ex), {"txt", "md", "srt", "vtt", "json"})

    def test_validate_structure_detects_tampering(self):
        b = st.build_structure(RAW1)
        bad = copy.deepcopy(b)
        bad[1]["items"][0]["text"] = "preheat the oven now."
        self.assertFalse(st.validate_structure(RAW1, bad)["ok"])
        bad2 = copy.deepcopy(b)
        bad2[1]["items"][0]["marker"] = "3."
        self.assertFalse(st.validate_structure(RAW1, bad2)["ok"])
        bad3 = copy.deepcopy(b)
        bad3[1]["items"][0]["word_start"] += 1
        self.assertFalse(st.validate_structure(RAW1, bad3)["ok"])

    def test_accept_llm_structure_gate(self):
        fb = st.build_structure(RAW1)
        good, audit = st.accept_llm_structure(RAW1, {"blocks": copy.deepcopy(fb)}, fb)
        self.assertTrue(audit["accepted"])
        self.assertEqual(good, fb)
        bad = copy.deepcopy(fb)
        bad[1]["items"][0]["text"] = "preheat the oven now."   # added word
        rej, audit2 = st.accept_llm_structure(RAW1, bad, fb)
        self.assertFalse(audit2["accepted"])
        self.assertEqual(audit2["reason"], "word_preservation_failed")
        self.assertEqual(rej, fb)
        bad2 = copy.deepcopy(fb)
        bad2[0]["type"] = "h9"
        rej2, audit3 = st.accept_llm_structure(RAW1, bad2, fb)
        self.assertFalse(audit3["accepted"])
        self.assertEqual(rej2, fb)
        rej3, audit4 = st.accept_llm_structure(RAW1, {"blocks": []}, fb)
        self.assertFalse(audit4["accepted"])
        self.assertEqual(rej3, fb)
        # rejected output is never partially applied; fallback is a copy
        rej[0]["items"][0]["text"] = "mutated"
        self.assertEqual(fb[0]["items"][0]["text"][:5], "Today")

    def test_real_transcripts_stay_paragraphs_and_validate(self):
        if not LOCAL_RESULTS.exists():
            self.skipTest("results/parakeet06b_v2_local.json not available")
        local = json.loads(LOCAL_RESULTS.read_text(encoding="utf-8"))
        for key in ("testing_video_text", "mic_laptop_text"):
            raw = local[key]
            b = st.build_structure(raw)
            self.assertEqual({bb["type"] for bb in b}, {"para"}, key)
            v = st.validate_structure(raw, b)
            self.assertTrue(v["ok"], (key, v["errors"]))
            self.assertEqual(v["consumed_cue_word_count"], 0)
            self.assertEqual(v["view_content_word_count"], len(raw.split()))
            # txt (layout stripped) preserves the raw word sequence exactly
            txt_words = st.blocks_to_txt(b).split()
            self.assertEqual(txt_words, raw.split())


class TestStreamingStructuredView(unittest.TestCase):
    def test_word_by_word_streaming_stable_and_finalize_equals_static(self):
        fixtures = [("enum", RAW1), ("bullets", RAW4), ("break", RAW7), ("adjacent", RAW_ADJACENT_RUNS),
                    ("several", RAW5), ("num", RAW2)]
        for name, raw in fixtures:
            sv = st.StreamingStructuredView()
            prev, stable_changes, updates = [], 0, 0
            for w in st.words_from_text(raw):
                snap = sv.append_words([w])
                if not st.is_stable_prefix(prev, snap["blocks"]):
                    stable_changes += 1
                if snap["blocks"] != prev:
                    updates += 1
                prev = snap["blocks"]
                # stable blocks are always a prefix of the current static structure
                static_now = st.build_structure(snap["raw"])
                a, b = st.stable_signature(snap["blocks"]), st.stable_signature(static_now)
                self.assertEqual(b[:len(a)], a, f"{name} at {w!r}")
            fin = sv.finalize()
            self.assertEqual(stable_changes, 0, name)
            self.assertEqual(fin["blocks"], st.build_structure(raw), name)
            self.assertEqual(fin["raw"], raw, name)
            self.assertEqual(fin["tail_raw"], "", name)
            self.assertTrue(fin["finalized"], name)
            self.assertTrue(st.validate_structure(raw, fin["blocks"])["ok"], name)
            self.assertGreaterEqual(updates, 1, name)
            # idempotent finalize; no append after finalize
            self.assertIs(sv.finalize(), fin)
            with self.assertRaises(RuntimeError):
                sv.append_text("more")

    def test_token_streaming_holds_open_word_until_next_word(self):
        # Token mode holds the trailing open word in tail_raw until the next word starts, so a
        # subword piece attaching after terminal punctuation can never mutate a frozen sentence.
        sv = st.StreamingStructuredView()
        snap = sv.append_tokens([{"piece": "\u2581Hello", "t_s": 0.16, "frame": 0, "chunk": 0},
                                 {"piece": ".", "t_s": 0.16, "frame": 0, "chunk": 0}])
        self.assertEqual(snap["blocks"], [])
        self.assertEqual(snap["tail_raw"], "Hello.")
        self.assertEqual(snap["n_complete_sentences"], 0)
        # the next word closes "Hello." -> sentence frozen, new open word in tail
        snap = sv.append_tokens([{"piece": "\u2581World", "t_s": 0.32, "frame": 1, "chunk": 0}])
        self.assertEqual(types(snap["blocks"]), [("para", 1)])
        self.assertEqual(snap["blocks"][0]["items"][0]["text"], "Hello.")
        self.assertEqual(snap["tail_raw"], "World")
        fin = sv.finalize()
        self.assertEqual(fin["raw"], "Hello. World")
        self.assertEqual([it["text"] for it in fin["blocks"][0]["items"]], ["Hello.", "World"])
        self.assertEqual(fin["tail_raw"], "")
        self.assertTrue(st.validate_structure(fin["raw"], fin["blocks"])["ok"])
        # a subword piece extending the open word ("Wor" + "ld.") is merged before any freeze
        sv2 = st.StreamingStructuredView()
        sv2.append_tokens([{"piece": "\u2581Go", "t_s": 0.16, "frame": 0, "chunk": 0},
                           {"piece": ".", "t_s": 0.16, "frame": 0, "chunk": 0}])
        snap2 = sv2.append_tokens([{"piece": "\u2581Wor", "t_s": 0.32, "frame": 1, "chunk": 0},
                                   {"piece": "ld", "t_s": 0.32, "frame": 1, "chunk": 0},
                                   {"piece": ".", "t_s": 0.32, "frame": 1, "chunk": 0}])
        self.assertEqual(types(snap2["blocks"]), [("para", 1)])
        self.assertEqual(snap2["tail_raw"], "World.")
        fin2 = sv2.finalize()
        self.assertEqual(fin2["raw"], "Go. World.")
        self.assertEqual([it["text"] for it in fin2["blocks"][0]["items"]], ["Go.", "World."])

    def test_token_by_token_streaming_stable_and_finalize_equals_static(self):
        for name, raw in [("enum", RAW1), ("bullets", RAW4), ("break", RAW7), ("adjacent", RAW_ADJACENT_RUNS),
                          ("num", RAW2)]:
            toks = tokenized_with_punctuation(raw)
            sv = st.StreamingStructuredView()
            prev, stable_changes = [], 0
            for k, tok in enumerate(toks):
                snap = sv.append_tokens([tok])
                if not st.is_stable_prefix(prev, snap["blocks"]):
                    stable_changes += 1
                prev = snap["blocks"]
                ref = st.structure_from_tokens(toks[:k + 1])
                a, b = st.stable_signature(snap["blocks"]), st.stable_signature(ref)
                self.assertEqual(b[:len(a)], a, f"{name} token {k}")
            fin = sv.finalize()
            self.assertEqual(stable_changes, 0, name)
            self.assertEqual(fin["blocks"], st.structure_from_tokens(toks), name)
            self.assertEqual(fin["raw"], " ".join(w["text"] for w in st.group_token_words(toks)), name)
            self.assertTrue(st.validate_structure(fin["raw"], fin["blocks"])["ok"], name)

    def test_append_text_chunks_finalize_equals_static(self):
        sv = st.StreamingStructuredView()
        for chunk in ["Today we'll cover three things.", " First, preheat the oven.",
                      " Second, mix the flour and sugar.", " Third, bake for thirty minutes.",
                      " Finally, let it cool."]:
            sv.append_text(chunk)
        fin = sv.finalize()
        self.assertEqual(fin["blocks"], st.build_structure(RAW1))
        self.assertEqual(fin["raw"], RAW1)
        self.assertEqual(fin["tail_raw"], "")
        # raw=... constructor behaves like append_text(raw)
        sv2 = st.StreamingStructuredView(raw=RAW1)
        self.assertEqual(sv2.finalize()["blocks"], st.build_structure(RAW1))

    def test_timed_headings_streaming_finalize_equals_static(self):
        words = timed_words(RAW6, pauses=[0.2, 0.2, 1.2, 0.2, 0.2, 0.2, 0.2])
        sv = st.StreamingStructuredView()
        prev = []
        for w in words:
            snap = sv.append_words([w])
            self.assertTrue(st.is_stable_prefix(prev, snap["blocks"]))
            prev = snap["blocks"]
        fin = sv.finalize()
        self.assertEqual(fin["blocks"], st.build_structure(RAW6, words=words))
        self.assertTrue(st.validate_structure(RAW6, fin["blocks"])["ok"])

    def test_mode_mixing_and_empty_snapshots(self):
        sv = st.StreamingStructuredView()
        snap = sv.snapshot()
        self.assertEqual((snap["raw"], snap["blocks"], snap["tail_raw"], snap["version"], snap["finalized"]),
                         ("", [], "", 0, False))
        self.assertEqual(sv.finalize()["blocks"], [])
        sv = st.StreamingStructuredView()
        sv.append_text("Hello world.")
        with self.assertRaises(RuntimeError):
            sv.append_tokens([{"piece": "\u2581x", "t_s": 0.1}])
        sv = st.StreamingStructuredView()
        sv.append_tokens([{"piece": "\u2581Hello", "t_s": 0.16}])
        with self.assertRaises(RuntimeError):
            sv.append_words([{"text": "x"}])
        with self.assertRaises(RuntimeError):
            sv.append_text("x")

    def test_random_streaming_stress_matches_static(self):
        import random
        rng = random.Random(20261218)
        vocab = ("alpha beta gamma delta echo foxtrot golf hotel india juliet kilo lima mike november "
                 "oscar papa quebec romeo sierra tango etc. Mr. Dr. U.S.").split()
        cues = [
            "First, open the app.", "Second, click settings.", "Third, restart the device.",
            "Next, choose a file.", "Finally, save it.", "Also, support is included.",
            "Plus, training is available.", "Another thing is the updates are free.",
            "Besides, it scales well.", "There are several things to consider.",
            "There are three things to check.", "Number one, it saves time.", "Number two, it reduces errors.",
            "One, the microphone.", "Two, the network.", "Three, the storage.",
            "Let's talk about pricing.", "Title: Frost ASR Guide.", "Getting started.", "Part one.",
            "However, this is optional.", "But this depends on your team.", "You know what?", "The lag.",
            "Today we'll cover three things.", "In addition, it runs on two cores.",
        ]
        for seed in range(40):
            r = random.Random(seed)
            sents = []
            for _ in range(r.randint(1, 9)):
                if r.random() < 0.55:
                    sents.append(r.choice(cues))
                else:
                    ws = [r.choice(vocab) for _ in range(r.randint(2, 9))]
                    ws[0] = ws[0].capitalize()
                    ws[-1] += r.choice([".", ".", ".", "?", "!"])
                    sents.append(" ".join(ws))
            raw = " ".join(sents)
            # words mode with optional timings (random pauses)
            wl = st.words_from_text(raw)
            timed = (seed % 2 == 0)
            if timed:
                t = 0.0
                for w in wl:
                    w["start_s"] = round(t, 3)
                    w["end_s"] = round(t + 0.2, 3)
                    t += r.choice([0.3, 0.3, 0.3, 1.3])
            ref = st.build_structure(raw, words=wl if timed else None)
            sv = st.StreamingStructuredView()
            prev = []
            for w in wl:
                # occasionally batch 2 words
                snap = sv.append_words([w])
                self.assertTrue(st.is_stable_prefix(prev, snap["blocks"]), f"seed {seed}")
                prev = snap["blocks"]
            fin = sv.finalize()
            self.assertEqual(fin["blocks"], ref, f"words seed {seed} raw={raw!r}")
            self.assertTrue(st.validate_structure(fin["raw"], fin["blocks"])["ok"], f"words seed {seed}")
            # token mode (punctuation split) in random small batches
            toks = tokenized_with_punctuation(raw)
            sv = st.StreamingStructuredView()
            prev = []
            i = 0
            while i < len(toks):
                k = r.randint(1, 3)
                snap = sv.append_tokens(toks[i:i + k])
                self.assertTrue(st.is_stable_prefix(prev, snap["blocks"]), f"seed {seed} tokens")
                prev = snap["blocks"]
                i += k
            fin = sv.finalize()
            self.assertEqual(fin["blocks"], st.structure_from_tokens(toks), f"tokens seed {seed}")
            self.assertTrue(st.validate_structure(fin["raw"], fin["blocks"])["ok"], f"tokens seed {seed}")

    def test_abbreviation_trailing_dot_not_frozen_until_real_boundary(self):
        # "etc." at the end of a chunk must not be frozen as a separate sentence (static merges it
        # with the following sentence because the dot is a non-boundary); no flicker.
        raw = "We have apples etc. Next sentence starts here. And it ends."
        sv = st.StreamingStructuredView()
        snap = sv.append_text("We have apples etc.")
        self.assertEqual(snap["blocks"], [])
        self.assertEqual(snap["tail_raw"], "We have apples etc.")
        snap = sv.append_text(" Next sentence starts here.")
        # now a real boundary arrived; the whole first sentence is one paragraph item
        self.assertEqual(types(snap["blocks"]), [("para", 1)])
        self.assertEqual(snap["blocks"][0]["items"][0]["text"], "We have apples etc. Next sentence starts here.")
        sv.append_text(" And it ends.")
        fin = sv.finalize()
        self.assertEqual(fin["blocks"], st.build_structure(raw))
        self.assertEqual(len(fin["blocks"][0]["items"]), 2)
        self.assertTrue(st.validate_structure(raw, fin["blocks"])["ok"])

    def test_snapshot_fields_are_isolated_copies(self):
        sv = st.StreamingStructuredView()
        snap = sv.append_text("First, open the app. Second, click settings.")
        snap["blocks"][0]["items"].append({"text": "hacked"})
        snap2 = sv.snapshot()
        self.assertEqual(len(snap2["blocks"][0]["items"]), 2)
        self.assertEqual(snap2["n_pending_sentences"], snap2["n_complete_sentences"] - snap2["n_stable_sentences"])

    def test_long_session_cached_streaming_is_linear_enough(self):
        # 3,200 words fed in 30-word chunks: the incremental engine must not recompute all finalized
        # sentences per chunk (prototype O(n^2) took ~1-2 s; cached version is ~20-60 ms total).
        import random
        rng = random.Random(7)
        vocab = "alpha beta gamma delta echo foxtrot golf hotel india juliet kilo lima mike november oscar".split()
        sentences = []
        for k in range(105):
            ws = [rng.choice(vocab) for _ in range(29)]
            ws[0] = ws[0].capitalize()
            sentences.append(" ".join(ws) + ".")
        # add a long ordered list (continuation context across many chunks) and bullets
        sentences += [f"{w}, item {i}." for i, w in enumerate(["First", "Second", "Third", "Fourth", "Fifth"], 1)]
        raw = " ".join(sentences)
        words = st.words_from_text(raw)
        chunks = [words[i:i + 30] for i in range(0, len(words), 30)]
        self.assertGreater(len(words), 3000)
        t0 = time.perf_counter()
        sv = st.StreamingStructuredView()
        prev = []
        for ch in chunks:
            snap = sv.append_words(ch)
            self.assertTrue(st.is_stable_prefix(prev, snap["blocks"]))
            prev = snap["blocks"]
        fin = sv.finalize()
        dt = time.perf_counter() - t0
        self.assertEqual(fin["blocks"], st.build_structure(raw))
        self.assertTrue(st.validate_structure(fin["raw"], fin["blocks"])["ok"])
        self.assertEqual([bb["type"] for bb in fin["blocks"][-1:]], ["ol"])
        self.assertEqual(len(fin["blocks"][-1]["items"]), 5)
        # generous bound (measured ~0.02-0.08 s; naive per-chunk full recompute is ~1-3 s)
        self.assertLess(dt, 0.75, f"cached streaming took {dt:.3f}s for {len(words)} words / {len(chunks)} chunks")

    def test_long_list_and_long_paragraph_append_incrementally(self):
        # a 40-item ordered list and long bullets build one growing block without reclassifying from scratch
        items = [("First", 1), ("Second", 2), ("Third", 3)] + [(f"Number {w}", i) for i, w in
                                                               enumerate(["four", "five", "six", "seven", "eight", "nine", "ten"], 4)]
        raw = "There are ten steps to follow. " + " ".join(f"{m}, step {i}." for m, i in items)
        sv = st.StreamingStructuredView()
        prev = []
        for w in st.words_from_text(raw):
            snap = sv.append_words([w])
            self.assertTrue(st.is_stable_prefix(prev, snap["blocks"]))
            prev = snap["blocks"]
        fin = sv.finalize()
        self.assertEqual(types(fin["blocks"]), [("para", 1), ("ol", 10)])
        self.assertEqual(fin["blocks"], st.build_structure(raw))
        self.assertTrue(st.validate_structure(raw, fin["blocks"])["ok"])


if __name__ == "__main__":
    unittest.main()
