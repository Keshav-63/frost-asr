"""Pure tests for experiments/exp41_sibling_stream_bench.py (M5 sibling benchmark).

No sherpa-onnx / ORT inference, no network, no heavy_eval.lock, no sleeps.
"""
from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp41_sibling_stream_bench as m5  # noqa: E402


# ---------------------------------------------------------------------------
# config handling / registry
# ---------------------------------------------------------------------------
def test_registry_required_and_optional_configs():
    assert m5.REQUIRED_KEYS == ("nemotron_160ms", "nemotron_560ms", "unified_560ms")
    assert set(m5.MODEL_CONFIGS) == {"nemotron_160ms", "nemotron_560ms", "unified_560ms", "unified_240ms"}
    for key in m5.REQUIRED_KEYS:
        assert m5.MODEL_CONFIGS[key].role == "required"
    assert m5.MODEL_CONFIGS["unified_240ms"].role == "optional"


def test_registry_urls_sizes_and_names():
    seen = set()
    for key, cfg in m5.MODEL_CONFIGS.items():
        assert cfg.key == key
        assert cfg.url == m5.RELEASE_BASE + cfg.archive_name
        assert cfg.url.startswith("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/")
        assert cfg.archive_bytes > 400_000_000
        assert cfg.archive_name.endswith(".tar.bz2")
        assert cfg.chunk_key == f"{cfg.chunk_nominal_ms}ms"
        assert f"{cfg.chunk_nominal_ms}ms" in cfg.archive_name
        assert cfg.archive_name not in seen
        seen.add(cfg.archive_name)
    nem = [m5.MODEL_CONFIGS[k] for k in ("nemotron_160ms", "nemotron_560ms")]
    assert [c.chunk_nominal_ms for c in nem] == [160, 560]
    assert all("nemotron-speech-streaming-en-0.6b" in c.archive_name for c in nem)
    uni = [c for c in m5.MODEL_CONFIGS.values() if c.model_key == "unified"]
    assert len(uni) == 2 and all("streaming-560ms" in c.archive_name or "streaming-240ms" in c.archive_name for c in uni)


def test_registry_verified_archive_byte_values():
    # Values verified against GitHub release asset Content-Length (asr-models tag) and HEAD requests.
    assert m5.MODEL_CONFIGS["nemotron_160ms"].archive_bytes == 463945198
    assert m5.MODEL_CONFIGS["nemotron_560ms"].archive_bytes == 463945051
    assert m5.MODEL_CONFIGS["unified_560ms"].archive_bytes == 501360769
    assert m5.MODEL_CONFIGS["unified_240ms"].archive_bytes == 501358456


@pytest.mark.parametrize("spec,expected", [
    ("nemotron:160ms", "nemotron_160ms"), ("nemotron:560ms", "nemotron_560ms"),
    ("nemotron:560", "nemotron_560ms"), ("NEMOTRON / 160MS", "nemotron_160ms"),
    ("nemotron_160ms", "nemotron_160ms"), ("unified:560ms", "unified_560ms"),
    ("parakeet_unified:560ms", "unified_560ms"), ("parakeet-unified/560ms", "unified_560ms"),
    ("parakeet-unified-en-0.6b:240ms", "unified_240ms"),
])
def test_parse_model_spec_valid(spec, expected):
    assert m5.parse_model_spec(spec).key == expected


@pytest.mark.parametrize("spec", ["nemotron", "nemotron:80ms", "bogus:560ms", "unified:160ms", "", ":"])
def test_parse_model_spec_invalid(spec):
    with pytest.raises(ValueError):
        m5.parse_model_spec(spec)


def test_parse_model_specs_dedup_and_order():
    cfgs = m5.parse_model_specs("nemotron:560ms, nemotron:160ms,nemotron:560ms")
    assert [c.key for c in cfgs] == ["nemotron_560ms", "nemotron_160ms"]


def test_parse_dataset_list_aliases_and_errors():
    assert m5.parse_dataset_list("libri,tv,E22,monsoon,libri90") == ["libri90", "tv", "earnings22", "monsoon20"]
    assert m5.parse_dataset_list("") == []
    with pytest.raises(ValueError):
        m5.parse_dataset_list("commonvoice")


def test_result_filename_and_path(tmp_path):
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    assert m5.result_filename(cfg) == "wave16_m5_nemotron_160ms.json"
    assert m5.result_path(cfg, tmp_path) == tmp_path / "wave16_m5_nemotron_160ms.json"
    assert m5.result_filename(m5.MODEL_CONFIGS["unified_560ms"]) == "wave16_m5_unified_560ms.json"


def test_config_payload_fields():
    cfg = m5.MODEL_CONFIGS["unified_560ms"]
    info = {"sha256": "abc", "model_dir": "D", "files": {"encoder": {"bytes": 1}}}
    p = m5.config_payload(cfg, threads=2, model_info=info)
    assert p["key"] == "unified_560ms" and p["url"] == cfg.url and p["archive_sha256"] == "abc"
    assert p["threads"] == 2 and p["provider"] == "cpu" and p["model_files"] == info["files"]
    assert p["chunk_nominal_ms"] == 560


def test_config_payload_without_info():
    p = m5.config_payload(m5.MODEL_CONFIGS["nemotron_160ms"], threads=4)
    assert p["archive_sha256"] is None and p["model_files"] == {} and p["threads"] == 4


# ---------------------------------------------------------------------------
# model file discovery / disk preflight / URL verify / tar extract
# ---------------------------------------------------------------------------
def _write_model_dir(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for name in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
        (d / name).write_bytes(b"x" * 16)


def test_find_model_files_exact_and_nested(tmp_path):
    _write_model_dir(tmp_path / "pkg")
    f = m5.find_model_files(tmp_path / "pkg")
    assert f is not None and Path(f["dir"]) == tmp_path / "pkg"
    assert f["tokens"].name == "tokens.txt" and f["encoder"].name == "encoder.int8.onnx"
    f2 = m5.find_model_files(tmp_path)
    assert f2 is not None and Path(f2["dir"]) == tmp_path / "pkg"


def test_find_model_files_missing_or_incomplete(tmp_path):
    assert m5.find_model_files(tmp_path / "nope") is None
    d = tmp_path / "partial"
    d.mkdir()
    (d / "tokens.txt").write_bytes(b"x")
    (d / "encoder.int8.onnx").write_bytes(b"x")
    assert m5.find_model_files(tmp_path) is None


def test_find_model_files_fallback_names(tmp_path):
    d = tmp_path / "pkg"
    _write_model_dir(d)
    (d / "encoder.int8.onnx").rename(d / "encoder-epoch-1.onnx")
    f = m5.resolve_model_files(m5.MODEL_CONFIGS["nemotron_160ms"], models_dir=tmp_path) if d.name == "pkg" else None
    assert f is None  # resolve_model_files expects cfg.extract_dir name
    f2 = m5.find_model_files(d)
    assert f2 is not None and f2["encoder"].name == "encoder-epoch-1.onnx"


def test_resolve_model_files_extract_dir(tmp_path):
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    _write_model_dir(tmp_path / cfg.extract_dir)
    f = m5.resolve_model_files(cfg, models_dir=tmp_path)
    assert f is not None and Path(f["dir"]).name == cfg.extract_dir
    info = m5.model_info_existing(cfg, models_dir=tmp_path)
    assert info is not None and info["downloaded"] is False and info["files"]["encoder"]["bytes"] == 16
    assert m5.remove_model_artifacts(cfg, models_dir=tmp_path)["dir"] is True
    assert m5.resolve_model_files(cfg, models_dir=tmp_path) is None


def test_disk_preflight_threshold_boundary(tmp_path):
    need = m5.MIN_FREE_BYTES
    assert need == int(round(2.5 * 1024 ** 3))
    ok = m5.disk_preflight(tmp_path, free_fn=lambda p: need)
    assert ok["free_bytes"] == need
    with pytest.raises(m5.DiskPreflightError):
        m5.disk_preflight(tmp_path, free_fn=lambda p: need - 1)
    with pytest.raises(m5.DiskPreflightError):
        m5.disk_preflight(tmp_path, min_free_bytes=100, free_fn=lambda p: 99)
    out = m5.disk_preflight(tmp_path, min_free_bytes=100, free_fn=lambda p: 100)
    assert out["free_bytes"] == 100 and out["min_free_bytes"] == 100


def test_disk_preflight_blocks_before_any_network(tmp_path):
    calls = {"head": 0}

    def head_fn(url):
        calls["head"] += 1
        raise AssertionError("HEAD must not be called when disk preflight fails")

    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    with pytest.raises(m5.DiskPreflightError):
        m5.download_and_extract(cfg, models_dir=tmp_path / "models", free_fn=lambda p: 1000, head_fn=head_fn)
    assert calls["head"] == 0
    assert not (tmp_path / "models" / cfg.archive_name).exists()
    assert not (tmp_path / "models" / (cfg.archive_name + ".part")).exists()


def test_verify_url_ok_and_mismatch():
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    ok = m5.verify_url(cfg, head_fn=lambda u: (200, {"Content-Length": str(cfg.archive_bytes)}, u + "#f"))
    assert ok["ok"] is True and ok["content_length"] == cfg.archive_bytes and ok["final_url"].endswith("#f")
    bad_status = m5.verify_url(cfg, head_fn=lambda u: (404, {"Content-Length": str(cfg.archive_bytes)}, u))
    assert bad_status["ok"] is False
    bad_len = m5.verify_url(cfg, head_fn=lambda u: (200, {"Content-Length": "123"}, u))
    assert bad_len["ok"] is False and bad_len["content_length"] == 123
    no_len = m5.verify_url(cfg, head_fn=lambda u: (200, {}, u))
    assert no_len["ok"] is False and no_len["content_length"] is None


def _make_tar(path: Path, members: dict[str, bytes]):
    with tarfile.open(path, "w:bz2") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_safe_extract_tar_rejects_traversal(tmp_path):
    arc = tmp_path / "evil.tar.bz2"
    _make_tar(arc, {"../evil.txt": b"boom"})
    with pytest.raises(ValueError):
        m5._safe_extract_tar(arc, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_safe_extract_tar_rejects_symlink(tmp_path):
    arc = tmp_path / "link.tar.bz2"
    with tarfile.open(arc, "w:bz2") as tf:
        ti = tarfile.TarInfo("pkg/link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError):
        m5._safe_extract_tar(arc, tmp_path / "out")


def test_safe_extract_tar_extracts_and_finds_model(tmp_path):
    arc = tmp_path / "pkg.tar.bz2"
    members = {f"mypkg/{n}": b"abc" for n in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")}
    _make_tar(arc, members)
    names = m5._safe_extract_tar(arc, tmp_path)
    assert len(names) == 4
    f = m5.find_model_files(tmp_path)
    assert f is not None and Path(f["dir"]).name == "mypkg"


def test_remove_model_artifacts_archive_and_alt_dir(tmp_path):
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    arc = tmp_path / cfg.archive_name
    arc.write_bytes(b"z")
    (tmp_path / (cfg.archive_name + ".part")).write_bytes(b"p")
    alt = tmp_path / "alt_model_dir"
    _write_model_dir(alt)
    rem = m5.remove_model_artifacts(cfg, models_dir=tmp_path, model_dir=alt)
    assert rem["archive"] is True and rem["dir"] is True
    assert not arc.exists() and not alt.exists()


# ---------------------------------------------------------------------------
# metrics aggregation
# ---------------------------------------------------------------------------
def test_percentile_linear_type7():
    assert m5.percentile([1, 2, 3, 4], 0.50) == 2.5
    assert m5.percentile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert m5.percentile([5.0], 0.95) == 5.0
    assert m5.percentile([], 0.5) is None
    assert m5.percentile([None, float("nan"), 2.0], 0.5) == 2.0
    with pytest.raises(ValueError):
        m5.percentile([1, 2], 1.5)


def test_time_stats_basic_and_empty():
    s = m5.time_stats([10.0, 20.0, 30.0, 40.0])
    assert s["n"] == 4 and s["mean"] == 25.0 and s["p50"] == 25.0
    assert s["p95"] == pytest.approx(38.5) and s["max"] == 40.0
    e = m5.time_stats([])
    assert e == {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    assert m5.time_stats([None, float("nan")])["n"] == 0


def test_new_token_events_incremental_and_lag():
    ev, n = m5.new_token_events(0, ["a", "b"], [0.4, 0.8], 1.2, 1.0, chunk=3)
    assert n == 2 and len(ev) == 2
    assert ev[0]["piece"] == "a" and ev[0]["lag_s"] == pytest.approx(0.8) and ev[0]["chunk"] == 3
    assert ev[1]["lag_s"] == pytest.approx(0.4)
    ev2, n2 = m5.new_token_events(2, ["a", "b", "c"], [0.4, 0.8, 1.0], 1.6, 1.0)
    assert n2 == 3 and [e["piece"] for e in ev2] == ["c"] and ev2[0]["lag_s"] == pytest.approx(0.6)
    ev3, n3 = m5.new_token_events(3, ["a", "b", "c"], [0.4, 0.8, 1.0], 2.0, 1.0)
    assert ev3 == [] and n3 == 3


def test_new_token_events_rate_shrink_short_timestamps_and_bad_rate():
    ev, _ = m5.new_token_events(0, ["a"], [1.0], 1.0, rate=2.0)
    assert ev[0]["lag_s"] == pytest.approx(0.5)
    ev2, n2 = m5.new_token_events(3, ["a", "b"], [0.1, 0.2], 1.0, 1.0)
    assert ev2 == [] and n2 == 2
    ev3, n3 = m5.new_token_events(0, ["a", "b"], [0.5], 1.0, 1.0)
    assert n3 == 2 and len(ev3) == 1
    with pytest.raises(ValueError):
        m5.new_token_events(0, ["a"], [0.1], 1.0, rate=0.0)


def test_aggregate_unpaced_rows():
    rows = [
        {"audio_s": 10.0, "compute_s": 1.5, "wall_s": 2.0, "decode_ms": [100.0, 200.0], "accept_ms": [1.0],
         "n_tokens": 5, "text": "hello"},
        {"audio_s": 5.0, "compute_s": 1.0, "wall_s": 1.2, "decode_ms": [300.0, 400.0], "accept_ms": [3.0],
         "n_tokens": 2, "text": "  "},
    ]
    agg = m5.aggregate_unpaced_rows(rows)
    assert agg["n_utts"] == 2 and agg["audio_s"] == 15.0 and agg["compute_s"] == 2.5
    assert agg["compute_rtf"] == round(2.5 / 15.0, 6) and agg["e2e_rtf"] == round(3.2 / 15.0, 6)
    assert agg["n_decode_calls"] == 4 and agg["chunk_ms"]["p50"] == 250.0 and agg["chunk_ms"]["max"] == 400.0
    assert agg["chunk_ms"]["p95"] == pytest.approx(385.0)
    assert agg["accept_ms"]["n"] == 2 and agg["n_tokens"] == 7 and agg["empty_utts"] == 1


def test_aggregate_unpaced_rows_empty():
    agg = m5.aggregate_unpaced_rows([])
    assert agg["n_utts"] == 0 and agg["audio_s"] == 0.0
    assert agg["compute_rtf"] is None and agg["e2e_rtf"] is None
    assert agg["chunk_ms"]["n"] == 0 and agg["chunk_ms"]["p50"] is None


def test_aggregate_paced_rows_pooled_stats():
    rows = [
        {"audio_s": 10.0, "compute_s": 2.0, "wall_s": 10.5, "ttft_s": 0.8, "eos_finalize_s": 0.1,
         "tokens": [{"lag_s": 0.2}, {"lag_s": 0.4}], "decode_ms": [50.0, 60.0], "empty": False,
         "max_feed_lateness_s": 0.02, "late_feed_count": 3},
        {"audio_s": 12.0, "compute_s": 1.0, "wall_s": 12.4, "ttft_s": 1.0, "eos_finalize_s": 0.2,
         "tokens": [{"lag_s": 0.6}], "decode_ms": [70.0], "empty": True,
         "max_feed_lateness_s": 0.0, "late_feed_count": 0},
        {"audio_s": 3.0, "compute_s": 0.5, "wall_s": 3.1, "ttft_s": None, "eos_finalize_s": None,
         "tokens": [], "decode_ms": [], "empty": True},
    ]
    agg = m5.aggregate_paced_rows(rows)
    assert agg["status"] == "MEASURED" and agg["n_utts"] == 3 and agg["audio_s"] == 25.0
    assert agg["compute_rtf"] == round(3.5 / 25.0, 6) and agg["e2e_rtf"] == round(26.0 / 25.0, 6)
    assert agg["ttft_p50"] == pytest.approx(0.9) and agg["ttft_s_stats"]["n"] == 2
    assert agg["wall_lag_p50"] == pytest.approx(0.4) and agg["wall_lag_p95"] == pytest.approx(0.58)
    assert agg["n_tokens"] == 3 and agg["decode_calls"] == 3 and agg["chunk_ms"]["p50"] == 60.0
    assert agg["eos_finalize_s_stats"]["n"] == 2 and agg["empty_utts"] == 2
    assert agg["late_feed_count"] == 3 and agg["max_feed_lateness_s"] == 0.02


def test_aggregate_paced_rows_no_tokens_or_rows():
    agg = m5.aggregate_paced_rows([{"audio_s": 1.0, "compute_s": 0.1, "wall_s": 1.0, "ttft_s": None,
                                    "tokens": [], "decode_ms": [10.0]}])
    assert agg["ttft_p50"] is None and agg["wall_lag_p50"] is None and agg["n_tokens"] == 0
    e = m5.aggregate_paced_rows([])
    assert e["status"] == "NOT_MEASURED" and e["compute_rtf"] is None and e["n_utts"] == 0


def test_score_asr_rows_with_injected_whisper_counter():
    import re

    def fake_wc(ref, hyp):
        clean = lambda s: re.sub(r"[^\w\s]", "", s.lower()).split()  # noqa: E731
        r, h = clean(ref), clean(hyp)
        edits = sum(1 for a, b in zip(r, h) if a != b) + abs(len(r) - len(h))
        return {"edits": edits, "words": len(r), "penalty": 0 if r else len(h), "wer": edits / len(r) if r else None}

    out = m5.score_asr_rows(["Hello, world.", "Second one here."], ["hello world", "second one here"], wer_counts_fn=fake_wc)
    assert out["whisper"] == {"edits": 0, "words": 5, "penalty": 0, "zero_ref_utts": 0, "wer": 0.0}
    assert out["frost"]["edits"] == 0 and out["frost"]["words"] == 5 and out["frost"]["wer"] == 0.0
    bad = m5.score_asr_rows(["one two three"], ["one four"], wer_counts_fn=fake_wc)
    assert bad["whisper"]["edits"] == 2 and bad["whisper"]["words"] == 3 and bad["whisper"]["wer"] == round(2 / 3, 6)
    empty = m5.score_asr_rows([], [], wer_counts_fn=fake_wc)
    assert empty["whisper"]["wer"] is None and empty["frost"]["wer"] is None


def test_score_asr_rows_zero_ref_and_length_mismatch():
    def fake_wc(ref, hyp):
        r, h = ref.split(), hyp.split()
        edits = 0 if r == h else len(h)
        return {"edits": edits, "words": len(r), "penalty": len(h) if not r else 0}

    out = m5.score_asr_rows(["", "a b"], ["x y", "a b"], wer_counts_fn=fake_wc)
    assert out["whisper"]["zero_ref_utts"] == 1 and out["whisper"]["penalty"] == 2
    assert out["whisper"]["edits"] == 2 and out["whisper"]["words"] == 2 and out["whisper"]["wer"] == 1.0
    with pytest.raises(ValueError):
        m5.score_asr_rows(["a"], ["a", "b"], wer_counts_fn=fake_wc)


def _fabricated_latency(rows=None):
    rows = rows if rows is not None else [
        {"audio_s": 10.0, "compute_s": 1.8, "wall_s": 10.3, "ttft_s": 1.0, "tokens": [{"lag_s": 0.3}, {"lag_s": 0.5}],
         "decode_ms": [40.0, 50.0], "eos_finalize_s": 0.1},
    ]
    agg = m5.aggregate_paced_rows(rows)
    return {"status": "MEASURED", **agg, "protocol": "u24_paced22", "datasets": "u24_paced22",
            "ttft_p50_s": agg["ttft_p50"], "ttft_p95_s": agg["ttft_p95"],
            "wall_lag_p50_s": agg["wall_lag_p50"], "wall_lag_p95_s": agg["wall_lag_p95"]}


def _fabricated_datasets():
    return {
        "libri90": {"status": "MEASURED", "n_utts": 90, "audio_s": 626.7, "compute_s": 120.0, "compute_rtf": 0.1915,
                    "e2e_rtf": 0.2, "chunk_ms": {"n": 500, "mean": 60.0, "p50": 55.0, "p95": 90.0, "max": 150.0},
                    "wer_whisper": {"edits": 10, "words": 1000, "wer": 0.01},
                    "wer_frost": {"edits": 12, "words": 1000, "wer": 0.012}, "utterances": []},
        "tv": {"status": "MEASURED", "n_utts": 1, "audio_s": 43.375, "compute_s": 8.0, "compute_rtf": 0.184,
               "chunk_ms": {"p50": 58.0, "p95": 80.0, "max": 100.0},
               "wer_whisper": {"wer": 0.02}, "wer_frost": {"wer": 0.025}, "utterances": []},
        "monsoon20": {"status": "NOT_MEASURED", "reason": "audio directory absent: X", "path": "X"},
    }


def test_build_summary_with_latency_and_datasets():
    res = {"datasets": _fabricated_datasets(), "latency": _fabricated_latency(),
           "runtime": {"rss_before_mb": 100.0, "rss_load_mb": 800.0, "rss_load_delta_mb": 700.0,
                       "rss_peak_mb": 950.0, "load_s": 2.5}}
    s = m5.build_summary(res)
    assert s["chunk_ms_p50"] == 45.0 and s["chunk_ms_p95"] == pytest.approx(49.5) and s["chunk_ms_source"] == "paced_u24_paced22"
    assert s["rtf"] == round(1.8 / 10.0, 6) and s["ttft_p50_s"] == 1.0
    assert s["wall_lag_p50_s"] == 0.4 and s["wall_lag_p95_s"] == pytest.approx(0.49)
    assert s["rss_load_mb"] == 800.0 and s["rss_peak_mb"] == 950.0
    assert s["libri90_whisper_wer"] == 0.01 and s["libri90_frost_wer"] == 0.012
    assert s["tv_whisper_wer"] == 0.02 and s["tv_frost_wer"] == 0.025
    assert s["earnings22_oasr_pooled_wer"] is None and s["monsoon20_status"] == "NOT_MEASURED"
    assert s["monsoon20_reason"] == "audio directory absent: X"
    assert s["datasets_measured"] == ["libri90", "tv"]


def test_build_summary_fallback_unpaced_rtf_and_chunks():
    res = {"datasets": _fabricated_datasets(), "latency": {"status": "NOT_MEASURED", "reason": "x"}, "runtime": {}}
    s = m5.build_summary(res)
    assert s["chunk_ms_p50"] == 55.0 and s["chunk_ms_source"] == "unpaced_libri90"
    assert s["rtf"] == round((120.0 + 8.0) / (626.7 + 43.375), 6)
    assert "unpaced" in s["rtf_definition"]
    assert s["ttft_p50_s"] is None and s["wall_lag_p50_s"] is None
    assert s["libri90_chunk_ms_p50"] == 55.0 and s["libri90_compute_rtf"] == 0.1915


def test_build_summary_earnings22_fields_and_empty_result():
    res = {"datasets": {
        "earnings22": {"status": "MEASURED", "n_chunks": 341, "audio_s": 100.0, "compute_s": 20.0,
                       "chunk_ms": {"p50": 70.0, "p95": 90.0, "max": 120.0},
                       "oasr": {"oasr_official": {"pooled_wer": 0.071, "duration_weighted_wer": 0.072}}},
    }, "latency": {"status": "NOT_MEASURED"}}
    s = m5.build_summary(res)
    assert s["earnings22_oasr_pooled_wer"] == 0.071 and s["earnings22_oasr_dw_wer"] == 0.072
    assert s["earnings22_n_chunks"] == 341 and s["chunk_ms_source"] == "unpaced_earnings22"
    assert s["rtf"] == 0.2
    e = m5.build_summary({})
    assert e["rtf"] is None and e["datasets_measured"] == [] and e["monsoon20_status"] == "NOT_MEASURED"


def test_merge_result_new_existing_and_mismatch():
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    payload = m5.config_payload(cfg, threads=2)
    r1 = m5.merge_result(None, config_payload=payload, datasets_update={"libri90": {"status": "MEASURED", "audio_s": 1.0, "compute_s": 0.5}},
                         runtime_update={"rss_peak_mb": 900.0}, run_record={"datasets": ["libri90"]}, timestamp="T1")
    assert r1["measurement_label"] == "MEASURED" and r1["datasets"]["libri90"]["status"] == "MEASURED"
    assert r1["latency"]["status"] == "NOT_MEASURED" and len(r1["runs"]) == 1
    assert r1["summary"]["rtf"] == 0.5 and r1["updated_at_iso"] == "T1"
    r2 = m5.merge_result(r1, config_payload=payload, datasets_update={"tv": {"status": "MEASURED", "audio_s": 2.0, "compute_s": 0.5}},
                         latency_update=_fabricated_latency(), run_record={"datasets": ["tv"]}, timestamp="T2")
    assert set(r2["datasets"]) == {"libri90", "tv"} and r2["latency"]["status"] == "MEASURED"
    assert len(r2["runs"]) == 2 and r1["datasets"].keys() == {"libri90"}  # deep-copied
    assert r2["summary"]["ttft_p50_s"] == 1.0
    other = m5.config_payload(m5.MODEL_CONFIGS["nemotron_560ms"], threads=2)
    with pytest.raises(ValueError):
        m5.merge_result(r2, config_payload=other)


def test_merge_result_not_run_when_nothing_measured():
    cfg = m5.MODEL_CONFIGS["unified_560ms"]
    payload = m5.config_payload(cfg)
    r = m5.merge_result(None, config_payload=payload, datasets_update={"monsoon20": {"status": "NOT_MEASURED", "reason": "absent"}})
    assert r["measurement_label"] == "NOT_RUN" and r["summary"]["datasets_measured"] == []


# ---------------------------------------------------------------------------
# monsoon20 loader / status file
# ---------------------------------------------------------------------------
def test_monsoon20_absent_not_measured(tmp_path):
    items, status = m5.load_monsoon20_audio(base=tmp_path / "monsoon_missing")
    assert items == [] and status["status"] == "NOT_MEASURED"
    assert "absent" in status["reason"] and str(tmp_path / "monsoon_missing") in status["reason"]
    d = tmp_path / "empty_monsoon"
    d.mkdir()
    items2, status2 = m5.load_monsoon20_audio(base=d)
    assert items2 == [] and "refs.json absent" in status2["reason"]


def test_monsoon20_reads_wavs_and_refs(tmp_path):
    import soundfile as sf
    base = tmp_path / "monsoon"
    base.mkdir()
    (base / "refs.json").write_text(json.dumps([{"id": "clipA", "text": "hello world"}, {"id": "clipB", "text": "second clip"}]), encoding="utf-8-sig")
    for name, text_id in (("clipA.wav", "a"), ("clipB.wav", "b")):
        sf.write(str(base / name), np.zeros(int(0.05 * 16000), dtype=np.float32), 16000, subtype="PCM_16")
    items, status = m5.load_monsoon20_audio(base=base)
    assert status["status"] == "MEASURED" and len(items) == 2
    assert items[0]["key"] == "clipA" and items[0]["ref"] == "hello world"
    assert items[1]["ref"] == "second clip" and items[0]["audio"].dtype == np.float32
    assert abs(items[0]["dur_s"] - 0.05) < 0.01
    lim_items, _ = m5.load_monsoon20_audio(base=base, limit=1)
    assert len(lim_items) == 1


def test_load_paced_items_none_and_unknown():
    assert m5.load_paced_items("none") == []
    assert m5.load_paced_items("off") == []
    with pytest.raises(ValueError):
        m5.load_paced_items("earnings22")


def test_load_paced_items_u24_requires_real_data():
    # Real-data guard, still no inference: raises only when cache/protocol totals disagree.
    try:
        items = m5.load_u24_paced_items()
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        pytest.skip(f"dataset cache unavailable: {e}")
    assert len(items) == 22
    assert abs(sum(it["dur_s"] for it in items) - m5.U24_PACED_AUDIO_S) <= m5.U24_PACED_AUDIO_TOL_S
    assert all(it["ref"] for it in items) and all(it["audio"].dtype == np.float32 for it in items)
    assert [it["dataset"] for it in items].count("canaries") == 12
    assert [it["dataset"] for it in items].count("libri90") == 10
    assert {it["key"] for it in items} == set(m5.U24_CANARY_KEYS) | set(m5.U24_LIBRI90_KEYS)


def test_update_status_file_and_load(tmp_path):
    p = tmp_path / "status.json"
    m5.update_status_file("nemotron_160ms", "NOT_RUN", "lock busy", path=p, extra={"lock_wait_s": 0.0})
    doc = m5.update_status_file("nemotron_560ms", "MEASURED", "ok", path=p)
    assert doc["configs"]["nemotron_160ms"]["reason"] == "lock busy"
    assert doc["configs"]["nemotron_560ms"]["status"] == "MEASURED"
    loaded = m5.load_status(p)
    assert set(loaded["configs"]) == {"nemotron_160ms", "nemotron_560ms"}
    assert m5.load_status(tmp_path / "absent.json") == {}


def test_rss_snapshot_shape():
    snap = m5.rss_snapshot()
    assert "rss_mb" in snap and "peak_rss_mb" in snap
    if snap["rss_mb"] is not None:
        assert snap["rss_mb"] > 0 and snap["peak_rss_mb"] >= snap["rss_mb"] - 1e-6


# ---------------------------------------------------------------------------
# report rendering
# ---------------------------------------------------------------------------
def _baselines():
    return m5.load_baselines(ROOT / "results")


def test_render_markdown_baselines_and_not_run_rows():
    md = m5.render_markdown({}, _baselines(), {"nemotron_160ms": {"status": "NOT_RUN", "reason": "heavy_eval.lock busy for > 20s"}},
                            status_meta={"environment": {"lock": {"path": "L", "present": True, "mtime_iso": "T", "age_s": 5},
                                                         "disk_free_gib": 2.6, "sherpa_onnx_version": "2.0.4"},
                                         "notes": ["test note"]})
    assert "U24 (parakeet-tdt-0.6b-v2, Q16/A24)" in md and "U24H14" in md
    assert "3.391" in md and "2.585" in md and "0.1763" in md
    assert "2.703" in md and "2.496" in md and "0.1589" in md
    row_n160 = [l for l in md.splitlines() if l.startswith("| nemotron-speech-streaming-en-0.6b (160 ms")][0]
    assert "NOT_RUN" in row_n160
    row_n560 = [l for l in md.splitlines() if l.startswith("| nemotron-speech-streaming-en-0.6b (560 ms")][0]
    assert "NOT_RUN" in row_n560
    row_uni = [l for l in md.splitlines() if l.startswith("| parakeet-unified-en-0.6b (streaming 560 ms")][0]
    assert "NOT_RUN" in row_uni
    assert "heavy_eval.lock busy for > 20s" in md and "test note" in md
    assert "Monsoon20" in md and "NOT_MEASURED" in md
    assert "run-all" in md and "tests/test_exp41_sibling_bench.py" in md


def test_render_markdown_measured_result_row_and_detail():
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    payload = m5.config_payload(cfg, threads=2, model_info={"sha256": "deadbeef", "model_dir": "M", "files": {}})
    latency = _fabricated_latency()
    latency.update({"n_utts": 22, "audio_s": 245.69, "n_tokens": 400, "e2e_rtf": 1.01,
                    "chunk_ms": {"n": 1000, "mean": 42.0, "p50": 40.0, "p95": 55.0, "max": 90.0},
                    "ttft_p50": 0.9, "ttft_p95": 1.1, "wall_lag_p50": 0.4, "wall_lag_p95": 0.75,
                    "ttft_p50_s": 0.9, "ttft_p95_s": 1.1, "wall_lag_p50_s": 0.4, "wall_lag_p95_s": 0.75,
                    "eos_finalize_s_stats": {"p50": 0.05}, "late_feed_count": 0, "max_feed_lateness_s": 0.0})
    ds = _fabricated_datasets()
    ds["earnings22"] = {"status": "MEASURED", "n_chunks": 341, "n_parents": 6, "audio_s": 6900.0, "compute_s": 1300.0,
                        "compute_rtf": 0.188, "e2e_rtf": 0.19, "chunk_ms": {"p50": 60.0, "p95": 90.0, "max": 120.0},
                        "oasr": {"oasr_official": {"pooled_wer": 0.0712, "duration_weighted_wer": 0.0721,
                                                   "total_edits": 100, "ref_len": 1400, "ins": 10, "del": 20, "sub": 70},
                                 "legacy_whisper_naive": {"pooled_wer": 0.075}, "frost_wer": {"pooled_wer": 0.078}},
                        "rows_jsonl": "rows.jsonl"}
    res = m5.merge_result(None, config_payload=payload, datasets_update=ds, latency_update=latency,
                          runtime_update={"threads": 2, "sherpa_onnx_version": "2.0.4", "python": "3.11.4",
                                          "load_s": 3.2, "lock_wait_s": 0.1, "contention_flag": False,
                                          "rss_before_mb": 300.0, "rss_load_mb": 1100.0, "rss_peak_mb": 1250.0})
    res["cleanup"] = {"promoted": False, "archive_deleted": True, "model_dir_deleted": True}
    md = m5.render_markdown({"nemotron_160ms": res}, _baselines(), {}, status_meta={})
    row = [l for l in md.splitlines() if l.startswith("| nemotron-speech-streaming-en-0.6b (160 ms")][0]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "40.0 / 55.0 / 90.0" and cells[2] == "0.1800" and cells[3] == "0.900"
    assert cells[4] == "0.400 / 0.750" and cells[5] == "1100.0 / 1250.0"
    assert cells[6] == "1.000% / 1.200%" and cells[7] == "2.000% / 2.500%"
    assert cells[8] == "7.120%" and cells[9] == "NOT_MEASURED" and cells[10] == "MEASURED"
    assert "deadbeef" in md and "OASR pooled=7.120%" in md and "rows_jsonl=`rows.jsonl`" in md
    assert "promoted=False, archive_deleted=True, model_dir_deleted=True" in md
    row_560 = [l for l in md.splitlines() if l.startswith("| nemotron-speech-streaming-en-0.6b (560 ms")][0]
    assert "NOT_RUN" in row_560


def test_render_markdown_no_paced_status():
    cfg = m5.MODEL_CONFIGS["unified_560ms"]
    payload = m5.config_payload(cfg)
    res = m5.merge_result(None, config_payload=payload, datasets_update={"libri90": _fabricated_datasets()["libri90"]})
    md = m5.render_markdown({"unified_560ms": res}, _baselines())
    row = [l for l in md.splitlines() if l.startswith("| parakeet-unified-en-0.6b (streaming 560 ms")][0]
    assert "MEASURED (no paced)" in row
    assert "paced latency**: `NOT_MEASURED` — paced latency not run" in md


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------
def test_parse_args_defaults_run_and_run_all():
    ap = m5.build_parser()
    a = ap.parse_args(["run", "--model", "nemotron:160ms"])
    assert a.cmd == "run" and a.datasets == "libri90,tv,earnings22,monsoon20"
    assert a.paced_datasets == "u24_paced22" and a.feed_ms == 100.0 and a.rate == 1.0 and a.threads == 2
    assert a.lock_max_wait is None and a.keep_model is False and a.out_json == ""
    b = ap.parse_args(["run-all", "--models", "nemotron:160ms,nemotron:560ms", "--datasets", "libri90,tv",
                       "--paced-datasets", "u24_paced22", "--lock-max-wait", "30", "--limit", "10"])
    assert b.cmd == "run-all" and b.models == "nemotron:160ms,nemotron:560ms" and b.limit == 10
    assert b.lock_max_wait == 30.0


def test_parse_args_plan_download_report():
    ap = m5.build_parser()
    a = ap.parse_args(["plan", "--check-data"])
    assert a.cmd == "plan" and a.check_data is True and a.models == ",".join(m5.DEFAULT_MODEL_SPECS)
    b = ap.parse_args(["download", "--model", "unified:560ms", "--min-free-gb", "2.5"])
    assert b.model == "unified:560ms"
    c = ap.parse_args(["report", "--doc", "D.md", "--status-json", "S.json"])
    assert c.doc == "D.md" and c.status_json == "S.json"


def test_main_usage_error_returns_2(capsys):
    assert m5.main(["run", "--model", "bogus:1ms"]) == 2
    assert "usage error" in capsys.readouterr().err


def test_main_disk_blocked_returns_4_without_network(tmp_path, monkeypatch):
    # download subcommand: free space too low -> DiskPreflightError -> rc 4, no HEAD/download attempted.
    calls = {"head": 0}
    monkeypatch.setattr(m5, "free_bytes", lambda *a, **k: 10)
    monkeypatch.setattr(m5, "verify_url", lambda *a, **k: calls.__setitem__("head", calls["head"] + 1))
    rc = m5.main(["download", "--model", "nemotron:160ms", "--models-dir", str(tmp_path), "--min-free-gb", "2.5"])
    assert rc == 4 and calls["head"] == 0


def test_main_plan_smoke(capsys, tmp_path):
    rc = m5.main(["plan", "--models", "nemotron:160ms", "--models-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "nemotron_160ms" in out and "present=False" in out and "disk free" in out


# ---------------------------------------------------------------------------
# runner pipeline with a pure fake recognizer (no sherpa/ORT/lock/network/sleeps)
# ---------------------------------------------------------------------------
class _FakeResult:
    def __init__(self, text, tokens, timestamps):
        self.text = text
        self.tokens = tokens
        self.timestamps = timestamps


class _FakeStream:
    def __init__(self, ready_every):
        self.ready_every = int(ready_every)
        self.accepted = 0
        self.decoded = 0
        self.finished = False
        self.tokens = []
        self.timestamps = []

    def accept_waveform(self, sr, piece):
        assert int(sr) == 16000
        self.accepted += len(piece)

    def input_finished(self):
        self.finished = True


class _FakeRecognizer:
    def __init__(self, ready_every=320, emit=True):
        self.ready_every = int(ready_every)
        self.emit = emit
        self.decode_calls = 0

    def create_stream(self):
        return _FakeStream(self.ready_every)

    def is_ready(self, s):
        if s.finished:
            return s.decoded < s.accepted
        return (s.accepted - s.decoded) >= self.ready_every

    def decode_stream(self, s):
        self.decode_calls += 1
        s.decoded = min(s.accepted, s.decoded + self.ready_every)
        if self.emit:
            s.tokens.append(f"w{self.decode_calls}")
            s.timestamps.append(round(s.decoded / 16000.0, 6))

    def get_result_all(self, s):
        return _FakeResult(" ".join(s.tokens), list(s.tokens), list(s.timestamps))


class _FakeClock:
    def __init__(self, start=0.0):
        self.t = float(start)
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(float(s))
        self.t += max(0.0, float(s))


def test_run_unpaced_utterance_fake_recognizer():
    rec = _FakeRecognizer(ready_every=320)
    row = m5.run_unpaced_utterance(rec, np.zeros(960, dtype=np.float32), feed_ms=20.0, key="u1", dataset="d")
    assert row["audio_s"] == 0.06 and row["n_decode_calls"] == 3 and row["n_tokens"] == 3
    assert row["text"] == "w1 w2 w3"
    assert len(row["decode_ms"]) == 3 and len(row["accept_ms"]) == 3
    assert row["compute_s"] >= 0.0 and row["wall_s"] >= row["compute_s"]
    assert row["key"] == "u1" and row["dataset"] == "d"
    silent = m5.run_unpaced_utterance(_FakeRecognizer(ready_every=320, emit=False), np.zeros(960, dtype=np.float32),
                                      feed_ms=20.0, key="u2")
    assert silent["text"] == "" and silent["n_tokens"] == 0 and silent["n_decode_calls"] == 3


def test_run_paced_utterance_fake_recognizer_and_clock():
    rec = _FakeRecognizer(ready_every=320)
    clock = _FakeClock(0.0)
    row = m5.run_paced_utterance(rec, np.zeros(960, dtype=np.float32), feed_ms=20.0, rate=1.0, key="p1",
                                 dataset="u24", clock=clock.now, sleep=clock.sleep)
    assert row["n_tokens"] == 3 and [t["piece"] for t in row["tokens"]] == ["w1", "w2", "w3"]
    assert row["ttft_s"] == pytest.approx(0.02)
    assert row["audio_s"] == 0.06 and row["wall_s"] == pytest.approx(0.06)
    assert all(t["lag_s"] == pytest.approx(0.0) for t in row["tokens"])
    assert [t["t_s"] for t in row["tokens"]] == [0.02, 0.04, 0.06]
    assert [t["chunk"] for t in row["tokens"]] == [0, 1, 2]
    assert row["eos_finalize_s"] == pytest.approx(0.0)
    assert row["compute_s"] == pytest.approx(0.0)
    assert row["late_feed_count"] == 0 and row["max_feed_lateness_s"] == 0.0
    assert row["n_regressions"] == 0 and row["empty"] is False and row["text"] == "w1 w2 w3"
    assert len(clock.sleeps) == 3 and all(abs(s - 0.02) < 1e-9 for s in clock.sleeps)
    # zero emissions -> TTFT None, empty True
    row2 = m5.run_paced_utterance(_FakeRecognizer(ready_every=320, emit=False), np.zeros(960, dtype=np.float32),
                                  feed_ms=20.0, rate=1.0, key="p2", clock=clock.now, sleep=clock.sleep)
    assert row2["ttft_s"] is None and row2["n_tokens"] == 0 and row2["empty"] is True
    with pytest.raises(ValueError):
        m5.run_paced_utterance(rec, np.zeros(10, dtype=np.float32), rate=0.0, clock=clock.now, sleep=clock.sleep)


def test_run_dataset_unpaced_fake_recognizer(monkeypatch):
    monkeypatch.setattr(m5, "score_asr_rows", lambda refs, hyps, wn=None: {
        "whisper": {"edits": 1, "words": 6, "penalty": 0, "zero_ref_utts": 0, "wer": round(1 / 6, 6)},
        "frost": {"edits": 2, "words": 6, "wer": round(2 / 6, 6)}})
    items = [{"key": "u1", "ref": "hello world", "audio": np.zeros(960, dtype=np.float32)},
             {"key": "u2", "ref": "one two", "audio": np.zeros(960, dtype=np.float32)}]
    out = m5.run_dataset_unpaced(_FakeRecognizer(ready_every=320), items, "libri90", feed_ms=20.0, progress_every=0)
    assert out["status"] == "MEASURED" and out["n_utts"] == 2 and out["audio_s"] == 0.12
    assert out["n_decode_calls"] == 6 and out["chunk_ms"]["n"] == 6
    assert out["compute_rtf"] is not None and out["e2e_rtf"] is not None
    assert out["wer_whisper"]["wer"] == round(1 / 6, 6) and out["wer_frost"]["wer"] == round(2 / 6, 6)
    assert out["utterances"][0]["key"] == "u1" and out["utterances"][0]["ref"] == "hello world"
    assert out["utterances"][0]["text"] == "w1 w2 w3" and out["utterances"][0]["chunk_ms"]["n"] == 3
    assert "decode_ms" not in out["utterances"][0]


def test_run_paced_dataset_fake_rows(monkeypatch):
    def fake_paced(rec, audio, *, feed_ms=100.0, rate=1.0, key="", dataset="", **kw):
        return {"key": key, "dataset": dataset, "audio_s": 2.0, "wall_s": 2.1, "compute_s": 0.4,
                "eos_finalize_s": 0.1, "ttft_s": 0.5, "n_tokens": 1, "text": "hi", "empty": False,
                "tokens": [{"index": 0, "piece": "hi", "t_s": 0.1, "wall_s": 0.5, "lag_s": 0.4, "chunk": 0}],
                "decode_ms": [100.0, 300.0], "accept_ms": [1.0, 1.0], "n_regressions": 0,
                "max_feed_lateness_s": 0.0, "late_feed_count": 0}

    monkeypatch.setattr(m5, "run_paced_utterance", fake_paced)
    items = [{"key": "a", "ref": "", "audio": np.zeros(10, dtype=np.float32), "dataset": "canaries"},
             {"key": "b", "ref": "", "audio": np.zeros(10, dtype=np.float32), "dataset": "libri90"}]
    out = m5.run_paced_dataset(_FakeRecognizer(), items, dataset_label="u24_paced22", feed_ms=100.0, rate=1.0,
                               threads=2, protocol="u24_paced22")
    assert out["status"] == "MEASURED" and out["n_utts"] == 2 and out["protocol"] == "u24_paced22"
    assert out["ttft_p50"] == 0.5 and out["ttft_p50_s"] == 0.5 and out["wall_lag_p50"] == 0.4 and out["wall_lag_p50_s"] == 0.4
    assert out["wall_lag_p95"] == pytest.approx(0.4)
    assert out["compute_rtf"] == round(0.8 / 4.0, 6) and out["chunk_ms"]["p50"] == 200.0
    assert out["utterances"][0]["lag_stats"]["p50"] == 0.4
    assert "decode_ms" not in out["utterances"][0] and out["utterances"][0]["tokens"][0]["piece"] == "hi"
    assert out["utterances"][0]["chunk_ms"]["n"] == 2


def test_run_one_lock_busy_marks_not_run(tmp_path, monkeypatch):
    class BusyLock:
        def __init__(self, *a, **k):
            self.wait_s = 0.0

        def __enter__(self):
            raise TimeoutError("busy")

        def __exit__(self, *a):
            return False

    status_path = tmp_path / "status.json"
    orig_update = m5.update_status_file
    monkeypatch.setattr(m5, "_get_heavy_lock_cls", lambda: BusyLock)
    monkeypatch.setattr(m5, "update_status_file",
                        lambda key, status, reason="", **kw: orig_update(key, status, reason, path=status_path, **kw))
    out_json = tmp_path / "out.json"
    args = m5.build_parser().parse_args(["run", "--model", "nemotron:160ms", "--datasets", "libri90",
                                         "--paced-datasets", "none", "--out-json", str(out_json),
                                         "--lock-max-wait", "5", "--no-report"])
    rc = m5.run_one(args, m5.MODEL_CONFIGS["nemotron_160ms"])
    assert rc == 3 and not out_json.exists()
    doc = json.loads(status_path.read_text(encoding="utf-8"))
    assert doc["configs"]["nemotron_160ms"]["status"] == "NOT_RUN"
    assert "heavy_eval.lock busy" in doc["configs"]["nemotron_160ms"]["reason"]


def test_run_one_full_flow_with_fake_recognizer(tmp_path, monkeypatch):
    class FakeLock:
        def __init__(self, max_wait_s=None, verbose=True):
            self.wait_s = 0.0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    status_path = tmp_path / "status.json"
    orig_update = m5.update_status_file
    monkeypatch.setattr(m5, "_get_heavy_lock_cls", lambda: FakeLock)
    monkeypatch.setattr(m5, "update_status_file",
                        lambda key, status, reason="", **kw: orig_update(key, status, reason, path=status_path, **kw))
    monkeypatch.setattr(m5, "_import_sherpa", lambda: type("SO", (), {"__version__": "2.0.4"})())
    monkeypatch.setattr(m5, "build_recognizer", lambda files, threads=2, debug=False: (_FakeRecognizer(320), 0.012))
    monkeypatch.setattr(m5, "model_info_existing", lambda cfg, models_dir=None: None)
    downloads = []

    def fake_download(cfg, *, models_dir, **kw):
        d = Path(models_dir) / cfg.extract_dir
        _write_model_dir(d)
        arc = Path(models_dir) / cfg.archive_name
        arc.write_bytes(b"archive")
        downloads.append(cfg.key)
        return {"sha256": "cafe", "archive_bytes": cfg.archive_bytes, "archive_name": cfg.archive_name,
                "archive_deleted_after_extract": False, "model_dir": str(d),
                "files": {"tokens": {"path": str(d / "tokens.txt")}}, "downloaded": True, "download_s": 0.01,
                "free_gib_before": 3.0, "free_gib_after": 2.5, "url_verification": {"ok": True}}

    monkeypatch.setattr(m5, "download_and_extract", fake_download)
    monkeypatch.setattr(m5, "load_libri90_audio", lambda limit=None, cache_dir=None: [
        {"key": "u1", "ref": "hello world", "dur_s": 0.06, "audio": np.zeros(960, dtype=np.float32)},
        {"key": "u2", "ref": "one two", "dur_s": 0.06, "audio": np.zeros(960, dtype=np.float32)}])
    monkeypatch.setattr(m5, "load_monsoon20_audio", lambda *a, **k: ([], {"status": "NOT_MEASURED", "reason": "absent in test"}))
    monkeypatch.setattr(m5, "load_paced_items", lambda *a, **k: [])
    monkeypatch.setattr(m5, "_load_exp1a", lambda: type("E1A", (), {"get_whisper_normalizer": staticmethod(lambda: (lambda s: s.lower()))})())
    monkeypatch.setattr(m5, "score_asr_rows", lambda refs, hyps, wn=None: {
        "whisper": {"edits": 0, "words": 5, "penalty": 0, "zero_ref_utts": 0, "wer": 0.0},
        "frost": {"edits": 0, "words": 5, "wer": 0.0}})
    monkeypatch.setattr(m5, "git_info", lambda repo=m5.ROOT: {"git_sha": "abc", "git_dirty": True})
    models_dir = tmp_path / "models"
    out_json = tmp_path / "out.json"
    args = m5.build_parser().parse_args([
        "run", "--model", "nemotron:160ms", "--datasets", "libri90", "--paced-datasets", "none",
        "--models-dir", str(models_dir), "--out-json", str(out_json), "--no-report", "--fresh", "--feed-ms", "20"])
    cfg = m5.MODEL_CONFIGS["nemotron_160ms"]
    rc = m5.run_one(args, cfg)
    assert rc == 0, f"run_one failed with {rc}"
    assert downloads == [cfg.key]
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["measurement_label"] == "MEASURED" and doc["model"]["key"] == "nemotron_160ms"
    assert doc["model"]["archive_sha256"] == "cafe"
    l90 = doc["datasets"]["libri90"]
    assert l90["status"] == "MEASURED" and l90["n_utts"] == 2 and l90["audio_s"] == 0.12
    assert l90["wer_whisper"]["wer"] == 0.0 and l90["wer_frost"]["wer"] == 0.0
    assert l90["utterances"][0]["text"] == "w1 w2 w3"
    assert doc["datasets"]["monsoon20"] == {"status": "NOT_MEASURED", "reason": "absent in test"}
    assert doc["latency"]["status"] == "NOT_MEASURED"
    assert doc["summary"]["datasets_measured"] == ["libri90"]
    assert doc["summary"]["rtf"] is not None and doc["summary"]["chunk_ms_p50"] is not None
    assert doc["runtime"]["sherpa_onnx_version"] == "2.0.4" and doc["runtime"]["threads"] == 2
    assert doc["runtime"]["rss_load_mb"] is not None and doc["runtime"]["rss_peak_mb"] is not None
    assert doc["cleanup"]["promoted"] is False and doc["cleanup"]["model_dir_deleted"] is True
    assert doc["cleanup"]["archive_deleted"] is True
    assert not (models_dir / cfg.extract_dir).exists() and not (models_dir / cfg.archive_name).exists()
    assert len(doc["runs"]) == 1
    st = json.loads(status_path.read_text(encoding="utf-8"))
    assert st["configs"]["nemotron_160ms"]["status"] == "MEASURED"


def test_render_markdown_optional_config_note():
    md = m5.render_markdown({}, _baselines(), {}, status_meta={})
    assert "optional config not requested" in md
