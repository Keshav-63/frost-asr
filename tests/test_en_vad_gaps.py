"""Gap tests for EnglishVadSegmentSession NEW behaviors (vad_engine.py).

Run against repo code, no repo edits:
  set PYTHONPATH=C:\\Users\\Keshav suthar\\Desktop\\frost-asr
  python -m unittest test_en_vad_gaps -v

Session built via __new__ + fake recognizer returning tokens/timestamps.
Fake audio is block-encoded (1600-sample blocks filled with block_no+1) so
the fake recognizer can recover the absolute slice offset from seg[0];
zero-only slices (finalize pad) fall back to session._samples_seen-len(seg).
"""
import time
import unittest
from collections import deque

import numpy as np

from frost.types import StreamMetrics
from frost.vad_engine import EnglishVadSegmentSession

SR = 16000
BLOCK = 1600


def block_audio(n_blocks):
    """n_blocks*1600 samples; block b filled with float(b+1) (nonzero marker)."""
    return np.repeat(np.arange(1, n_blocks + 1, dtype=np.float32), BLOCK)


class FakeResult:
    def __init__(self, tokens, timestamps):
        self.tokens = tokens
        self.timestamps = timestamps
        self.text = "".join(tokens)


class FakeStream:
    def __init__(self, rec):
        self._rec = rec
        self.seg = None
        self._result = FakeResult([], [])

    def accept_waveform(self, sr, seg):
        assert sr == 16000
        self.seg = np.asarray(seg, dtype=np.float32)

    @property
    def result(self):
        return self._result


class FakeRec:
    """World-model recognizer over absolute-timed words (start,end,text).

    Emission rules:
    * word emitted iff it overlaps the decoded slice and
      end <= slice_hi - flush_samp   (flush_samp models TDT tail-flush:
      the last word needs trailing silence inside the decoded slice).
    * words in `unstable` are returned with a per-call-varying garbled
      text on slices shorter than 13 s (prefix/trailing-window decodes);
      whole-tail decodes (>=13 s, i.e. segment-final backstop) are clean.
    """

    def __init__(self, words, flush_samp=0, unstable=()):
        self.words = words
        self.flush_samp = flush_samp
        self.unstable = set(unstable)
        self.session = None
        self.calls = 0
        self.lo_seen = []  # (lo_abs, len(seg)) per decode, for assertions

    def create_stream(self):
        return FakeStream(self)

    def decode_stream(self, stream):
        self.calls += 1
        seg = stream.seg
        if seg is None or len(seg) == 0:
            stream._result = FakeResult([], [])
            return
        v = float(seg[0])
        if v > 0:  # block-encoded speech: lo is block-aligned in these tests
            lo = (int(round(v)) - 1) * BLOCK
        else:  # zero pad slice (finalize): hi == samples_seen for provisionals
            lo = self.session._samples_seen - len(seg)
        hi = lo + len(seg)
        self.lo_seen.append((lo, len(seg)))
        garble = len(seg) < 13 * SR
        toks, tss = [], []
        for wi, (ws, we, txt) in enumerate(self.words):
            if we <= lo or ws >= hi:
                continue
            if we > hi - self.flush_samp:
                continue
            if garble and wi in self.unstable:
                txt = f"x{wi}_{self.calls}"
            toks.append(" " + txt)
            tss.append((max(ws, lo) - lo) / SR)
        stream._result = FakeResult(toks, tss)


class FakeVadSeg:
    def __init__(self, start, samples):
        self.start = start
        self.samples = samples


class FakeVad:
    """sherpa-like VAD: front is a property; pop() CLEARS seg.samples."""

    def __init__(self, segs=()):
        self.q = deque(segs)
        self.popped = []

    def accept_waveform(self, arr):
        pass

    def flush(self):
        pass

    def empty(self):
        return not self.q

    @property
    def front(self):
        return self.q[0]

    def pop(self):
        seg = self.q.popleft()
        self.popped.append(seg)
        seg.samples = np.zeros(0, dtype=np.float32)  # sherpa clears on pop


def make_session(rec, vad=None):
    s = EnglishVadSegmentSession.__new__(EnglishVadSegmentSession)
    s._np = np
    s._rec = rec
    rec.session = s
    s._logit = False
    s._ws_boost = None
    s._beam_width = 16
    s._ws_paths = None
    s._tokens = None
    s._fb = s._win = s._sess = None
    s._vad = vad if vad is not None else FakeVad()
    s.pad_samp = int(0.4 * SR)
    s.max_seg_samp = int(30.0 * SR)
    s._prov_step_samp = int(0.5 * SR)
    s._prov_min_samp = int(0.6 * SR)
    s._chunks = deque()
    s._samples_seen = 0
    s._decoded_up_to = 0
    s._committed_text = ""
    s._decoded_s = 0.0
    s.metrics = StreamMetrics()
    s._t0 = time.perf_counter()
    s._finalized = False
    s._next_prov_at = s._prov_min_samp
    s._prov_span_start = 0
    s._last_prov_text = ""
    s._intra_commit = True
    s._intra_guard_samp = int(1.28 * SR)
    s._intra_min_seg_samp = int(10.0 * SR)
    s._intra_agree = 3
    s._seg_start_samp = 0
    s._prev_suf_words = []
    s._suf_hist = []
    s._prov_frontier = 0
    return s


def push_tracked(sess, master, step=BLOCK * 2 + BLOCK // 2):  # 0.25 s pushes
    """Push master in 0.25s steps; return (frontier_history, committed_deltas)."""
    hist, deltas, pos = [], [], 0
    while pos < len(master):
        evs = sess.push_audio(master[pos:pos + step])
        pos += step
        hist.append(sess._decoded_up_to)
        deltas += [e.text for e in evs if e.stability == "committed"]
    return hist, deltas


class TestTrailingWindowTruncation(unittest.TestCase):
    def _run(self, words, total_s, unstable):
        rec = FakeRec(words, unstable=unstable)
        sess = make_session(rec)
        master = block_audio(int(total_s * SR) // BLOCK)
        hist, deltas = push_tracked(sess, master)
        # truncation actually engaged: some decode slice started >0 with
        # len ~12s and lo slid between decodes
        truncated = [(lo, n) for lo, n in rec.lo_seen if lo > 0 and n <= 12 * SR + BLOCK]
        res = sess.finalize()
        return sess, rec, hist, deltas, res, truncated

    def test_dense_words_unstable_head_no_dup_monotonic_complete(self):
        words = [(i * SR, i * SR + SR // 2, f"w{i}") for i in range(20)]
        sess, rec, hist, deltas, res, trunc = self._run(words, 20, unstable={0})
        print(f"\n[dense] truncated_decodes={len(trunc)} frontier_hist_tail={hist[-3:]} "
              f"committed_text={sess.committed_text!r}")
        self.assertTrue(trunc, "trailing-window truncation never engaged")
        # frontier monotonicity (non-decreasing across every push)
        self.assertTrue(all(b >= a for a, b in zip(hist, hist[1:])),
                        f"frontier regressed: {hist}")
        # no duplicate committed words, no garbled token ever committed
        committed_words = sess.committed_text.split()
        self.assertEqual(len(committed_words), len(set(committed_words)),
                         f"duplicate commits: {committed_words}")
        self.assertFalse(any(w.startswith("x0") for w in committed_words))
        # segment-final backstop recovers everything, in order, exactly once
        self.assertEqual(committed_words, [f"w{i}" for i in range(20)])
        self.assertEqual(res.committed_text, sess.committed_text)

    def test_sparse_words_window_slides_past_unstable_head(self):
        # words every 3 s: head w0 never agrees (varying garble) -> stall ->
        # lo_d slides past w0 -> w1.. become suffix head and lock.
        words = [(i * 3 * SR, i * 3 * SR + SR // 2, f"w{i}") for i in range(7)]
        sess, rec, hist, deltas, res, trunc = self._run(words, 20, unstable={0})
        print(f"\n[sparse] truncated_decodes={len(trunc)} deltas={deltas} "
              f"committed_text={sess.committed_text!r}")
        self.assertTrue(trunc, "trailing-window truncation never engaged")
        self.assertTrue(all(b >= a for a, b in zip(hist, hist[1:])),
                        f"frontier regressed: {hist}")
        committed_words = sess.committed_text.split()
        self.assertEqual(len(committed_words), len(set(committed_words)),
                         f"duplicate commits: {committed_words}")
        self.assertFalse(any(w.startswith("x0") for w in committed_words))
        # desired: backstop recovers w0 too (no leapfrog loss)
        self.assertEqual(committed_words, [f"w{i}" for i in range(7)])


class TestFinalizeTailPad(unittest.TestCase):
    WORDS = [(0, SR // 2, "hello"), (SR, 3 * SR // 2, "world")]
    FLUSH = int(0.3 * SR)  # last word needs >=0.3s trailing silence in slice

    def _session_with_speech(self):
        rec = FakeRec(self.WORDS, flush_samp=self.FLUSH)
        sess = make_session(rec)
        speech = block_audio(int(1.5 * SR) // BLOCK)  # ends exactly at "world" end
        evs = sess.push_audio(speech)
        return sess, rec, evs

    def test_last_word_only_after_finalize_pad(self):
        sess, rec, evs = self._session_with_speech()
        prov = [e.text for e in evs if e.stability == "provisional"]
        print(f"\n[tailpad] pre-finalize committed={sess.committed_text!r} prov={prov}")
        self.assertEqual(sess.committed_text, "")
        self.assertTrue(any("hello" in p for p in prov))
        self.assertFalse(any("world" in p for p in prov),
                         "fake model broken: last word flushed without pad")
        res = sess.finalize()
        print(f"[tailpad] post-finalize committed={sess.committed_text!r}")
        self.assertEqual(sess.committed_text, "hello world")
        self.assertEqual(sess.committed_text.split().count("world"), 1)
        self.assertEqual(res.text, "hello world")
        # idempotent: second finalize must not duplicate the tail word
        sess.finalize()
        self.assertEqual(sess.committed_text, "hello world")

    def test_control_no_pad_tail_word_lost(self):
        # falsifiability control: same fake, commit WITHOUT the 660ms pad
        # (what finalize would do if the pad push were deleted).
        sess, rec, _ = self._session_with_speech()
        evs = []
        sess._commit_range(sess._decoded_up_to, sess._samples_seen, evs)
        print(f"\n[tailpad-control] no-pad committed={sess.committed_text!r}")
        self.assertEqual(sess.committed_text, "hello")


class TestVadDrainReadBeforePop(unittest.TestCase):
    def test_segment_commits_despite_pop_clearing_samples(self):
        words = [(0, SR // 2, "hello"), (SR, 3 * SR // 2, "world")]
        rec = FakeRec(words)
        seg = FakeVadSeg(start=0, samples=block_audio(int(2 * SR) // BLOCK))
        vad = FakeVad([seg])
        sess = make_session(rec, vad=vad)
        sess._chunks.append((0, block_audio(int(2 * SR) // BLOCK)))
        sess._samples_seen = 2 * SR
        evs = []
        sess._drain_vad_segments(evs)
        print(f"\n[vad-drain] committed={sess.committed_text!r} "
              f"decoded_up_to={sess._decoded_up_to} evs={[(e.stability, e.text) for e in evs]}")
        # hazard precondition: sherpa really did clear samples on pop, so a
        # pop-then-read implementation would compute end == start == 0 here
        # and silently skip the segment.
        self.assertEqual(len(seg.samples), 0)
        self.assertEqual(sess._decoded_up_to, 2 * SR)
        self.assertEqual(sess.committed_text, "hello world")
        committed = [e for e in evs if e.stability == "committed"]
        self.assertEqual(len(committed), 1)
        self.assertIn("world", committed[0].text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
