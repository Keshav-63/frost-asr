"""Pure tests for direct-path loading of cached patched encoder graphs.

These tests use synthetic cache files and mock ORT session construction; they do
not import ONNX Runtime, build a real graph, or run inference.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frost.stream import stateful_encoder as se  # noqa: E402


class _FakeModel:
    def __init__(self, payload: bytes):
        self.payload = payload

    def SerializeToString(self) -> bytes:
        return self.payload


class DirectPathLoaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.source = self.root / "encoder.int8.onnx"
        self.source.write_bytes(b"synthetic source; cache hits never read this")

    def tearDown(self):
        self._tmp.cleanup()

    def _cache_path(self) -> Path:
        return se._cache_file(self.root, 16, self.source, ())

    def _write_cache_hit(self) -> tuple[Path, bytes]:
        # The production cache-hit guard requires a >10,000,000-byte graph.
        payload = b"synthetic patched ONNX\x00" + bytes(10_000_001 - len(b"synthetic patched ONNX\x00"))
        path = self._cache_path()
        path.write_bytes(payload)
        return path, payload

    @staticmethod
    def _extras():
        return {"graph_opts": (), "linpos_params": None, "lookahead_q": 16}

    def test_existing_cache_uses_path_and_never_reads_model_bytes(self):
        cache_path, _ = self._write_cache_hit()
        fake_session = object()
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected read_bytes")) as read:
            with mock.patch.object(se, "create_ort_session", return_value=fake_session) as create:
                session = se.build_encoder_session(
                    self.source, cache_dir=self.root, check=False, graph_opts=(),
                )

        self.assertIs(session, fake_session)
        create.assert_called_once_with(str(cache_path), threads=2, arena=True)
        read.assert_not_called()

    def test_cache_miss_and_no_cache_keep_identical_in_memory_bytes_path(self):
        for use_cache in (False, True):
            with self.subTest(use_cache=use_cache):
                payload = b"exact serialized cache-miss bytes" + bytes([use_cache])
                fake_session = object()
                cache_dir = self.root if use_cache else None
                with mock.patch.object(
                    se, "_build_patched_model_ex",
                    return_value=(_FakeModel(payload), self._extras()),
                ) as build:
                    with mock.patch.object(se, "create_ort_session", return_value=fake_session) as create:
                        session = se.build_encoder_session(
                            self.source, cache_dir=cache_dir, check=False, graph_opts=(),
                        )

                self.assertIs(session, fake_session)
                build.assert_called_once_with(
                    self.source, lookahead_q=16, verbose=False, check=False, graph_opts=(),
                )
                create.assert_called_once_with(payload, threads=2, arena=True)
                if use_cache:
                    self.assertEqual(self._cache_path().read_bytes(), payload)

    def test_public_bytes_api_keeps_legacy_cache_hit_behavior(self):
        _, payload = self._write_cache_hit()
        with mock.patch.object(se, "_build_patched_model_ex", side_effect=AssertionError("unexpected rebuild")):
            loaded = se.build_patched_encoder_bytes(
                self.source, cache_dir=self.root, check=False, graph_opts=(),
            )
        self.assertIsInstance(loaded, bytes)
        self.assertEqual(loaded, payload)

    def test_direct_and_legacy_loaders_have_identical_input_sha256(self):
        cache_path, _ = self._write_cache_hit()
        legacy_bytes = se.build_patched_encoder_bytes(
            self.source, cache_dir=self.root, check=False, graph_opts=(),
        )
        with mock.patch.object(se, "create_ort_session", return_value=object()) as create:
            se.build_encoder_session(self.source, cache_dir=self.root, check=False, graph_opts=())
        direct_path = Path(create.call_args.args[0])

        streamed_sha256 = hashlib.sha256()
        with direct_path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                streamed_sha256.update(block)
        self.assertEqual(direct_path, cache_path)
        self.assertEqual(streamed_sha256.hexdigest(), hashlib.sha256(legacy_bytes).hexdigest())


if __name__ == "__main__":
    unittest.main()
