"""Pure unit tests for the optional per-chunk feature dump (Task 0.4 / Exp 3D).

No ORT / model loading: uses deterministic numpy fakes for the encoder session
and the TDT decoder/joiner.  Verifies:

* per-chunk required fields are emitted and computed from real chunk data;
  unavailable metrics are null (never fabricated);
* optional ``IncrementalTDT`` join stats are bit-identical to default decode
  when off and match manual softmax/log-prob math when on;
* JSONL + sidecar meta + done journal are valid, compact, resume-safe, and
  repair truncated/partial rows;
* the ``FeatureDumper`` callback does not mutate decoder/session outputs
  (with-dump vs without-dump run is bit-identical); default off leaves
  ``collect_join_stats`` / ``on_chunk`` / ``chunk.join_stats`` untouched.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import stateful_encoder as se  # noqa: E402
from frost.stream.feature_dump import (  # noqa: E402
    FEATURE_DUMP_SCHEMA,
    FEATURE_DUMP_VERSION,
    REQUIRED_FIELDS,
    FeatureDumper,
    chunk_feature_record,
    frame_norm_mean,
)


def _make_chunk(chunk_idx=0, core=16, *, rng=None, raw_mel_max=-2.5, n_tokens=2,
                join_stats="default"):
    """Build a real ``ChunkResult`` with deterministic frames/tokens/stats."""
    rng = rng or np.random.default_rng(1000 + int(chunk_idx))
    frames = rng.normal(size=(core, se.ENC_DIM)).astype(np.float32)
    ch = se.ChunkResult(
        chunk=int(chunk_idx), frames=frames, core=int(core), T_new=int(core) + 4,
        sub_start=0 if chunk_idx == 0 else 1, cache_len_before=0, cache_len_after=int(core),
        pos_core=se.SUBSAMPLE * int(core) * int(chunk_idx), T_total=int(core) + 4,
        window_start_mel=0, window_end_mel=se.SUBSAMPLE * (int(core) + 4),
        window_mel=se.SUBSAMPLE * (int(core) + 4), audio_ready_s=1.0, masked_frac=0.0,
        enc_s=0.1, emitted_before=0, emitted_after=int(core))
    toks = []
    for i in range(int(n_tokens)):
        toks.append(se.TokenEvent(index=i, frame=i * 4, token=10 + i, piece=f"▁t{i}",
                                  t_s=(i * 4 + 1) * se.FRAME_S, lag_s=0.1, chunk=int(chunk_idx),
                                  chunk_audio_ready_s=1.0))
    ch.tokens = toks
    ch.raw_mel_max = raw_mel_max
    ch.joiner = {"n_joins": 5, "n_blank_joins": 1, "frames_advanced": 4}
    if join_stats == "default":
        ch.join_stats = {"n_joins": 5, "n_blank_joins": 1, "p_blank_mean": 0.375,
                         "n_tokens": int(n_tokens), "token_logprob_mean": -0.625 if n_tokens else None,
                         "token_logprob_min": -1.25 if n_tokens else None}
    elif join_stats is None:
        ch.join_stats = None
    else:
        ch.join_stats = join_stats
    return ch


class TestChunkFeatureRecord(unittest.TestCase):
    def test_required_fields_and_values(self):
        ch = _make_chunk(3, 12, raw_mel_max=-1.25, n_tokens=2)
        rec = chunk_feature_record(ch, utt_id="utt-1", idx=7, parent_id="call-A",
                                   extra={"split": "test-clean"}, utt_key="test-clean:7")
        for f in REQUIRED_FIELDS:
            self.assertIn(f, rec)
        self.assertEqual(rec["chunk_idx"], 3)
        self.assertEqual(rec["utt_id"], "utt-1")
        self.assertEqual(rec["idx"], 7)
        self.assertEqual(rec["parent_id"], "call-A")
        self.assertEqual(rec["n_tok"], 2)
        self.assertEqual(rec["raw_mel_max_db"], -1.25)
        exp_norm = float(np.linalg.norm(ch.frames.astype(np.float64), axis=1).mean())
        self.assertAlmostEqual(rec["final_frame_norm_mean"], exp_norm, places=12)
        self.assertEqual(rec["joiner_p_blank_mean"], 0.375)
        self.assertEqual(rec["token_logprob_mean"], -0.625)
        self.assertEqual(rec["token_logprob_min"], -1.25)
        self.assertEqual(rec["core"], 12)
        self.assertEqual(rec["n_joins"], 5)
        self.assertEqual(rec["n_blank_joins"], 1)
        self.assertEqual(rec["frames_advanced"], 4)
        self.assertEqual(rec["split"], "test-clean")
        self.assertEqual(rec["utt_key"], "test-clean:7")

    def test_unavailable_metrics_are_null_not_faked(self):
        ch = _make_chunk(0, 12, raw_mel_max=None, n_tokens=2, join_stats=None)
        rec = chunk_feature_record(ch, utt_id="u", idx=0)
        self.assertIsNone(rec["raw_mel_max_db"])
        self.assertIsNone(rec["joiner_p_blank_mean"])
        self.assertIsNone(rec["token_logprob_mean"])
        self.assertIsNone(rec["token_logprob_min"])
        # trace-based counters still available from ChunkResult.joiner
        self.assertEqual(rec["n_joins"], 5)
        self.assertEqual(rec["n_blank_joins"], 1)
        self.assertEqual(rec["frames_advanced"], 4)
        # stats present but blank-only chunk -> token logprob undefined -> null
        ch2 = _make_chunk(1, 12, n_tokens=0)
        rec2 = chunk_feature_record(ch2, utt_id="u", idx=0)
        self.assertEqual(rec2["n_tok"], 0)
        self.assertIsNotNone(rec2["joiner_p_blank_mean"])
        self.assertIsNone(rec2["token_logprob_mean"])
        self.assertIsNone(rec2["token_logprob_min"])
        # non-finite values are sanitised to null
        ch3 = _make_chunk(2, 12, raw_mel_max=float("nan"),
                          join_stats={"p_blank_mean": float("inf"), "token_logprob_mean": float("nan")})
        rec3 = chunk_feature_record(ch3, utt_id="u", idx=0)
        self.assertIsNone(rec3["raw_mel_max_db"])
        self.assertIsNone(rec3["joiner_p_blank_mean"])
        self.assertIsNone(rec3["token_logprob_mean"])

    def test_frame_norm_mean_edge_cases(self):
        self.assertIsNone(frame_norm_mean(None))
        self.assertIsNone(frame_norm_mean(np.zeros((0, 1024), dtype=np.float32)))
        fr = np.array([[3.0, 4.0], [0.0, 5.0], [0.0, 0.0]], dtype=np.float32)
        self.assertAlmostEqual(frame_norm_mean(fr), (5.0 + 5.0 + 0.0) / 3.0, places=12)


class _FakeTDT:
    """Deterministic fake decoder+joiner (same interface IncrementalTDT wraps)."""

    def __init__(self):
        self.tokens = [f"▁p{i}" for i in range(se.VOCAB)]
        self.call = 0
        self.logits_seen = []

    def run_dec(self, token, states):
        out = np.full((1, 1, se.ENC_DIM), float(token) * 0.001, dtype=np.float32)
        return out, [states[0].copy(), states[1].copy()]

    def join(self, enc_frame, dec_out):
        i = self.call
        self.call += 1
        pattern = [(5, 1), (se.BLANK_ID, 1), (7, 0), (8, 2), (se.BLANK_ID, 2), (9, 3)]
        y, skip = pattern[i % len(pattern)]
        logits = np.full(se.VOCAB + se.N_DUR, -3.0, dtype=np.float32)
        logits[: se.VOCAB] = -2.0
        logits[y] = 1.5
        logits[(y + 1) % se.VOCAB] = 0.5
        logits[se.VOCAB + skip] = 3.0
        self.logits_seen.append(logits.copy())
        return logits


class _AlwaysBlankTDT(_FakeTDT):
    def join(self, enc_frame, dec_out):
        logits = np.full(se.VOCAB + se.N_DUR, -10.0, dtype=np.float32)
        logits[se.BLANK_ID] = 8.0
        logits[se.VOCAB + 1] = 3.0
        self.logits_seen.append(logits.copy())
        return logits


def _softmax_stats(logits):
    lv = np.asarray(logits[: se.VOCAB], dtype=np.float64)
    lse = float(lv.max()) + math.log(float(np.exp(lv - lv.max()).sum()))
    p_blank = math.exp(float(lv[se.BLANK_ID]) - lse)
    return lse, p_blank


class TestIncrementalTDTJoinStats(unittest.TestCase):
    def test_default_off_bit_identical_to_stats_on(self):
        frames = np.zeros((23, se.ENC_DIM), dtype=np.float32)
        off = se.IncrementalTDT(_FakeTDT())
        on = se.IncrementalTDT(_FakeTDT(), collect_join_stats=True)
        self.assertFalse(off.collect_join_stats)
        self.assertIsNone(off.last_join_stats)
        for sl in (frames[:7], frames[7:19], frames[19:]):
            recs_off = off.feed(sl)
            recs_on = on.feed(sl)
            self.assertEqual(recs_off, recs_on)
            self.assertEqual(off.last_feed_stats, on.last_feed_stats)
            self.assertEqual(off.pieces, on.pieces)
            self.assertEqual(off.trace, on.trace)
            self.assertEqual((off.tf, off.next_frame, off.n_frames, off.joins),
                             (on.tf, on.next_frame, on.n_frames, on.joins))
            self.assertTrue(np.array_equal(off.dec_out, on.dec_out))
            self.assertTrue(np.array_equal(off.states[0], on.states[0]))
            self.assertTrue(np.array_equal(off.states[1], on.states[1]))
            self.assertIsNone(off.last_join_stats)
            self.assertIsNotNone(on.last_join_stats)
        self.assertEqual(off.raw, on.raw)
        self.assertEqual(off.text, on.text)
        # stats values match manual softmax / log-prob math over the already-computed logits
        joiner = on.decoder
        self.assertEqual(len(joiner.logits_seen), on.joins)  # one logits entry per join
        logits = joiner.logits_seen
        lse_list = []
        pb_list = []
        for k in range(len(logits)):
            lv = np.asarray(logits[k][: se.VOCAB], dtype=np.float64)
            lse = float(lv.max()) + math.log(float(np.exp(lv - lv.max()).sum()))
            lse_list.append(lse)
            pb_list.append(math.exp(float(lv[se.BLANK_ID]) - lse))
        # final feed (frames[19:], 4 frames) stats from the tail of logits
        n_last = on.last_feed_stats["n_joins"]
        last_pb = pb_list[-n_last:]
        self.assertAlmostEqual(on.last_join_stats["p_blank_mean"], sum(last_pb) / len(last_pb), places=6)
        self.assertAlmostEqual(on.last_join_stats["n_joins"], n_last)
        self.assertEqual(on.last_join_stats["n_blank_joins"], on.last_feed_stats["n_blank_joins"])
        # token logprob mean over tokens emitted in the last feed (if any)
        last_recs = on.trace[-on.last_join_stats["n_tokens"]:] if on.last_join_stats["n_tokens"] else []
        if last_recs:
            tok_lps = []
            start_call = len(logits) - n_last
            for rec in last_recs:
                for k in range(start_call, len(logits)):
                    lv = np.asarray(logits[k][: se.VOCAB], dtype=np.float64)
                    if int(np.argmax(logits[k][: se.VOCAB])) == rec["token"]:
                        tok_lps.append(float(lv[rec["token"]]) - lse_list[k])
                        break
            self.assertAlmostEqual(on.last_join_stats["token_logprob_mean"],
                                   sum(tok_lps) / len(tok_lps), places=6)
            self.assertAlmostEqual(on.last_join_stats["token_logprob_min"], min(tok_lps), places=6)
        else:
            self.assertIsNone(on.last_join_stats["token_logprob_mean"])
        # reset / snapshot-restore clear last_join_stats
        snap = on.snapshot_state()
        on.reset()
        self.assertIsNone(on.last_join_stats)
        on.feed(frames[:5])
        self.assertIsNotNone(on.last_join_stats)
        on.restore_state(snap)
        self.assertIsNone(on.last_join_stats)
        self.assertIsNone(off.last_join_stats)

    def test_blank_only_feed_has_p_blank_and_null_token_logprob(self):
        inc = se.IncrementalTDT(_AlwaysBlankTDT(), collect_join_stats=True)
        recs = inc.feed(np.zeros((4, se.ENC_DIM), dtype=np.float32))
        self.assertEqual(recs, [])
        st = inc.last_join_stats
        self.assertEqual(st["n_tokens"], 0)
        self.assertEqual(st["n_blank_joins"], inc.last_feed_stats["n_joins"])
        self.assertIsNone(st["token_logprob_mean"])
        self.assertIsNone(st["token_logprob_min"])
        self.assertGreater(st["p_blank_mean"], 0.5)
        self.assertLessEqual(st["p_blank_mean"], 1.0)

    def test_empty_feed_stats_null(self):
        inc = se.IncrementalTDT(_FakeTDT(), collect_join_stats=True)
        recs = inc.feed(np.zeros((0, se.ENC_DIM), dtype=np.float32))
        self.assertEqual(recs, [])
        self.assertIsNone(inc.last_join_stats["p_blank_mean"])
        self.assertIsNone(inc.last_join_stats["token_logprob_mean"])


class TestFeatureDumper(unittest.TestCase):
    def test_sidecar_jsonl_meta_resume_and_repair(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "wave15" / "feat.jsonl"
            sig = {"config": "U24", "rescue": "rewind", "final_pass": "off"}
            d = FeatureDumper(path, benchmark="full_libri_bench", run_signature=sig,
                              stats_enabled=True, meta_extra={"threads": 2})
            self.assertTrue(path.parent.is_dir())
            self.assertTrue(d.meta_path.exists())
            self.assertEqual(d.completed_keys, set())
            # utterance 1: 3 chunks
            d.begin_utterance(utt_id="utt-a", utt_key="test-clean:0", idx=0,
                              parent_id=None, extra={"split": "test-clean"})
            chunks = [_make_chunk(i, 8) for i in range(3)]
            for ch in chunks:
                d.on_chunk(ch)
            self.assertEqual(d.end_utterance(chunks), 3)
            self.assertEqual(d.n_rows_written, 3)
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 3)
            for i, r in enumerate(rows):
                for f in REQUIRED_FIELDS:
                    self.assertIn(f, r)
                self.assertEqual(r["chunk_idx"], i)
                self.assertEqual(r["utt_id"], "utt-a")
                self.assertEqual(r["idx"], 0)
                self.assertIsNone(r["parent_id"])
                self.assertEqual(r["split"], "test-clean")
                self.assertEqual(r["n_tok"], 2)
                self.assertEqual(r["raw_mel_max_db"], -2.5)
                self.assertIsNotNone(r["final_frame_norm_mean"])
                self.assertIsNotNone(r["joiner_p_blank_mean"])
                self.assertIsNotNone(r["token_logprob_mean"])
            raw_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in raw_lines:
                self.assertNotIn(": ", ln)
                self.assertNotIn(", ", ln)
            meta = json.loads(d.meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["schema"], FEATURE_DUMP_SCHEMA)
            self.assertEqual(meta["version"], FEATURE_DUMP_VERSION)
            self.assertEqual(meta["benchmark"], "full_libri_bench")
            self.assertEqual(meta["run_signature"], sig)
            self.assertTrue(meta["tdt_join_stats"])
            self.assertEqual(set(meta["required_fields"]), set(REQUIRED_FIELDS))
            for f in REQUIRED_FIELDS:
                self.assertIn(f, meta["field_availability"])
            self.assertEqual(meta["meta_extra"]["threads"], 2)
            done = [json.loads(ln) for ln in d.done_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(done, [{"utt_key": "test-clean:0", "n_chunks": 3}])
            d.close()

            # resume: same signature opens, completed utt is deduped (no duplicate rows)
            d2 = FeatureDumper(path, benchmark="full_libri_bench", run_signature=sig,
                               stats_enabled=True, meta_extra={"threads": 2})
            self.assertEqual(d2.completed_keys, {"test-clean:0"})
            d2.begin_utterance(utt_id="utt-a", utt_key="test-clean:0", idx=0,
                               parent_id=None, extra={"split": "test-clean"})
            for ch in chunks:
                d2.on_chunk(ch)
            self.assertEqual(d2.end_utterance(chunks), 3)
            self.assertEqual(d2.n_rows_written, 0)
            self.assertEqual(d2.last_end["skipped_existing"], 1)
            self.assertEqual(len([ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]), 3)

            # rescue-like replay: stale chunk entries overwritten, extra stale index dropped by chunks
            d2.begin_utterance(utt_id="utt-b", utt_key="test-clean:1", idx=1,
                               parent_id=None, extra={"split": "test-clean"})
            for i in (0, 1, 2, 3):
                d2.on_chunk(_make_chunk(i, 8, raw_mel_max=-10.0 - i))
            replay = [_make_chunk(i, 8, raw_mel_max=-1.0 - i) for i in (0, 1, 2)]
            for i, ch in enumerate([_make_chunk(0, 8), _make_chunk(1, 8), _make_chunk(2, 8)]):
                d2.on_chunk(_make_chunk(i, 8, raw_mel_max=-1.0 - i))
            self.assertEqual(d2.end_utterance(replay), 3)
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rows_b = [r for r in rows if r["utt_id"] == "utt-b"]
            self.assertEqual([r["chunk_idx"] for r in rows_b], [0, 1, 2])
            self.assertEqual([r["raw_mel_max_db"] for r in rows_b], [-1.0, -2.0, -3.0])
            d2.close()

            # truncated garbage line + partial utterance rows -> repaired on reopen
            with path.open("a", encoding="utf-8") as f:
                f.write('{"chunk_idx":0,"utt_id":"partial"\n')
            partial = _make_chunk(0, 8)
            partial_row = chunk_feature_record(partial, utt_id="utt-c", idx=2, utt_key="test-clean:2")
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(partial_row, separators=(",", ":")) + "\n")
            d3 = FeatureDumper(path, benchmark="full_libri_bench", run_signature=sig,
                               stats_enabled=True, meta_extra={"threads": 2})
            self.assertEqual(d3.completed_keys, {"test-clean:0", "test-clean:1"})
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 6)
            self.assertNotIn("partial", path.read_text(encoding="utf-8"))
            # the incomplete utterance can now be appended cleanly
            d3.begin_utterance(utt_id="utt-c", utt_key="test-clean:2", idx=2,
                               parent_id=None, extra={"split": "test-clean"})
            c_chunks = [_make_chunk(i, 8) for i in range(2)]
            for ch in c_chunks:
                d3.on_chunk(ch)
            self.assertEqual(d3.end_utterance(c_chunks), 2)
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 8)
            self.assertEqual(len([r for r in rows if r["utt_id"] == "utt-c"]), 2)
            d3.close()

            # signature mismatch refuses to mix runs
            with self.assertRaises(RuntimeError):
                FeatureDumper(path, benchmark="full_libri_bench",
                              run_signature={"config": "U20H"}, stats_enabled=True)
            # unsigned existing dump refuses to open
            unsigned = Path(td) / "unsigned.jsonl"
            unsigned.write_text(json.dumps(partial_row) + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                FeatureDumper(unsigned, benchmark="full_libri_bench", run_signature=sig,
                              stats_enabled=True)

    def test_meta_stats_flag_and_attach_validation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.jsonl"
            d = FeatureDumper(p, benchmark="x", run_signature={"a": 1}, stats_enabled=False)
            self.assertFalse(d.meta["tdt_join_stats"])
            class _T:
                collect_join_stats = False
            class _S:
                tdt = _T()
                on_chunk = None
            s = _S()
            with self.assertRaises(ValueError):
                d.attach(s, collect_join_stats=True)
            d.attach(s, collect_join_stats=False)
            self.assertFalse(s.tdt.collect_join_stats)
            self.assertEqual(s.on_chunk, d.on_chunk)


class _FakeInfo:
    def __init__(self, name):
        self.name = name
        self.shape = []


class _FakeEncoderSession:
    """Deterministic pure-numpy stand-in for the patched combined encoder ORT session."""

    def __init__(self):
        self._out_names = None
        self._zero_cache = {}

    def get_inputs(self):
        names = ["audio_signal", "length", "sub_start", "attn_mask", "cache_len"]
        names += [f"conv_state_{k}" for k in range(se.NL)]
        names += [f"past_key_{k}" for k in range(se.NL)]
        names += [f"past_value_{k}" for k in range(se.NL)]
        return [_FakeInfo(n) for n in names]

    def get_outputs(self):
        names = ["outputs", "encoded_lengths"]
        names += [f"conv_state_next_{k}" for k in range(se.NL)]
        names += [f"present_key_{k}" for k in range(se.NL)]
        names += [f"present_value_{k}" for k in range(se.NL)]
        return [_FakeInfo(n) for n in names]

    def _zeros(self, shape):
        arr = self._zero_cache.get(shape)
        if arr is None:
            arr = np.zeros(shape, dtype=np.float32)
            self._zero_cache[shape] = arr
        return arr

    def run(self, out_names, feeds):
        E = int(feeds["attn_mask"].shape[2])
        past_len = int(np.asarray(feeds["cache_len"]).reshape(()))
        T_total = past_len + E
        base = np.arange(1, se.ENC_DIM + 1, dtype=np.float32) * 0.0002
        out = np.zeros((1, se.ENC_DIM, E), dtype=np.float32)
        for e in range(E):
            out[0, :, e] = base * float(e + 1 + past_len)
        d = {"outputs": out, "encoded_lengths": np.array([E], dtype=np.int64)}
        for k in range(se.NL):
            d[f"conv_state_next_{k}"] = self._zeros((1, se.ENC_DIM, 4))
            d[f"present_key_{k}"] = self._zeros((1, 8, 128, T_total))
            d[f"present_value_{k}"] = self._zeros((1, 8, T_total, 128))
        order = [o.name for o in self.get_outputs()]
        return [d[nm] for nm in order]


def _make_fake_session(collect_stats=False):
    enc = se.StatefulParakeetEncoder(
        _FakeEncoderSession(), core_q=16, lookahead=24, left_cache=128, cache_window=128,
        mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=False, conv_halo="none")
    inc = se.IncrementalTDT(_FakeTDT(), collect_join_stats=collect_stats)
    sess = se.StatefulParakeetSession(enc, inc, normalizer="running", final_pass="off", rescue="off")
    return sess, inc


class TestSessionFeatureDumpCallback(unittest.TestCase):
    def test_default_off_and_callback_does_not_mutate_outputs(self):
        rng = np.random.default_rng(7)
        mel = rng.normal(size=(se.N_MELS, 1000)).astype(np.float32)
        raw = rng.normal(loc=-5.0, scale=1.0, size=(se.N_MELS, 1008)).astype(np.float32)

        # ---- default off (no dumper, no stats, no callback) ----
        s0, inc0 = _make_fake_session(collect_stats=False)
        self.assertFalse(inc0.collect_join_stats)
        self.assertIsNone(s0.on_chunk)
        s0._raw_mel = raw.copy()
        res0 = s0.feed_mel(mel)
        fin0 = s0.finish()
        chunks0 = list(res0.chunks) + list(fin0.chunks)
        self.assertGreaterEqual(len(chunks0), 8)
        self.assertIsNone(inc0.last_join_stats)
        for ch in chunks0:
            self.assertIsNone(ch.join_stats)
            self.assertEqual(set(ch.joiner), {"n_joins", "n_blank_joins", "frames_advanced"})
        text0 = s0.text
        raw0 = s0.raw
        pics0 = [t.piece for t in s0.tokens]
        frames0 = [c.frames.copy() for c in chunks0]
        rmm0 = [c.raw_mel_max for c in chunks0]
        jnr0 = [dict(c.joiner) for c in chunks0]
        ntok0 = [len(c.tokens) for c in chunks0]

        # ---- feature dump on (+ real join stats) ----
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "wave15" / "session_feat.jsonl"
            d = FeatureDumper(path, benchmark="unit_test", run_signature={"mode": "fake"},
                              stats_enabled=True)
            s1, inc1 = _make_fake_session(collect_stats=False)
            prev_calls = []
            s1.on_chunk = prev_calls.append          # verify chaining of an existing callback
            d.attach(s1, collect_join_stats=True)
            self.assertTrue(inc1.collect_join_stats)
            self.assertIsNotNone(s1.on_chunk)
            self.assertIsNot(s1.on_chunk, prev_calls.append)
            s1._raw_mel = raw.copy()
            d.begin_utterance(utt_id="fake-utt", utt_key="test-clean:0", idx=0,
                              parent_id=None, extra={"split": "test-clean"})
            res1 = s1.feed_mel(mel)
            fin1 = s1.finish()
            chunks1 = list(res1.chunks) + list(fin1.chunks)
            # end_utterance flushed BEFORE any further calls; no checkpoint dependency here
            n_rows = d.end_utterance(chunks1)
            self.assertEqual(n_rows, len(chunks1))
            self.assertEqual(len(prev_calls), len(chunks1))
            d.close()

            # decoder/session outputs are bit-identical with dump+stats on vs default off
            self.assertEqual(s1.text, text0)
            self.assertEqual(s1.raw, raw0)
            self.assertEqual([t.piece for t in s1.tokens], pics0)
            self.assertEqual(len(chunks1), len(chunks0))
            for c1, c0, f0 in zip(chunks1, chunks0, frames0):
                self.assertEqual(c1.chunk, c0.chunk)
                self.assertEqual(c1.n_tokens, c0.n_tokens)
                self.assertTrue(np.array_equal(c1.frames, f0))
                self.assertEqual(c1.raw_mel_max, c0.raw_mel_max)
                self.assertEqual(c1.joiner, c0.joiner)
                self.assertIsNotNone(c1.join_stats)
                self.assertEqual(c1.join_stats["n_joins"], c0.joiner["n_joins"])
                self.assertEqual(c1.join_stats["n_blank_joins"], c0.joiner["n_blank_joins"])
                self.assertEqual(c1.join_stats["n_tokens"], len(c1.tokens))
            self.assertEqual([len(c.tokens) for c in chunks1], ntok0)
            self.assertEqual([c.raw_mel_max for c in chunks1], rmm0)
            self.assertEqual([dict(c.joiner) for c in chunks1], jnr0)

            # JSONL rows valid and consistent with the real chunk data
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), len(chunks1))
            rows = [json.loads(ln) for ln in lines]
            for i, (r, ch) in enumerate(zip(rows, chunks1)):
                for f in REQUIRED_FIELDS:
                    self.assertIn(f, r)
                self.assertEqual(r["chunk_idx"], i)
                self.assertEqual(r["utt_id"], "fake-utt")
                self.assertEqual(r["idx"], 0)
                self.assertIsNone(r["parent_id"])
                self.assertEqual(r["split"], "test-clean")
                self.assertEqual(r["n_tok"], len(ch.tokens))
                self.assertEqual(r["raw_mel_max_db"], ch.raw_mel_max)
                exp_norm = float(np.linalg.norm(ch.frames.astype(np.float64), axis=1).mean())
                self.assertAlmostEqual(r["final_frame_norm_mean"], exp_norm, places=12)
                self.assertIsNotNone(r["joiner_p_blank_mean"])
                self.assertGreaterEqual(r["joiner_p_blank_mean"], 0.0)
                self.assertLessEqual(r["joiner_p_blank_mean"], 1.0)
                if len(ch.tokens) > 0:
                    self.assertIsNotNone(r["token_logprob_mean"])
                    self.assertLessEqual(r["token_logprob_mean"], 0.0)
                else:
                    self.assertIsNone(r["token_logprob_mean"])
                self.assertIsNotNone(r["core_end_s"])
                # raw_mel_max matches manual slice over the seeded raw mel history
                a0 = se.SUBSAMPLE * ch.emitted_before
                a1 = se.SUBSAMPLE * (ch.emitted_before + ch.core)
                self.assertEqual(r["raw_mel_max_db"], float(raw[:, a0:a1].max()))


if __name__ == "__main__":
    unittest.main()
