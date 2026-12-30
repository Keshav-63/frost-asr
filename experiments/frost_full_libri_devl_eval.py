#!/usr/bin/env python3
"""Full-LibriSpeech Q8/A6 dual-state + DEVL evaluation (evaluation code only).

Candidate: Q8A6_DEVL_utt. Stable Q8/A6/N8_6 streaming and isolated lookahead
preview run for every utterance; the same frozen encoder then performs an
utterance-normalized single_shot_encode + batch_tdt final pass at EOS.

Primary accuracy: official Open ASR Leaderboard components
(EnglishTextNormalizer + kaldialign merge_compounds=True). OASR-normalized CER
uses the same normalizer with kaldialign over graphemes and is explicitly a
component-derived diagnostic, not an official OASR leaderboard column.

Checkpoints are per-utterance JSONL and resumable. Unpaced full-set timing is
compute/model-clock evidence, not acoustic word-end latency. The separate
paced22 stage uses a real 1x work-conserving stream clock and measures EOS
verification after streaming finish.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_locked_eval as fle  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import frost_step2_fast_checks as s2fc  # noqa: E402
from experiments import full_libri_bench as flb  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream.dual_state_live import DualStateEventStream  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402

SPLITS = (("test-clean", "test.clean.parquet", 2620),
          ("test-other", "test.other.parquet", 2939))
MODE = "Q8A6_DEVL_utt"
SUMMARY_SCHEMA = "frost.full_libri_devl_eval.v2"
TIMING_REVISION = "nested_decode_v2"
LEGACY_SCRIPT_SHA256 = frozenset({
    "e862694e6f074a9a08cfca63007988103a4628a57fee3d844050daa36ce67569",  # completed full v1
    "e70bbfc559ac68727a5eefb30cc0c093f3797f8d28ceb4f217fe80ced903ead4",  # completed paced v1
})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _script_sha256() -> str:
    return _sha256_file(Path(__file__).resolve())


def write_run_signature(ckpt_dir: Path, signature: dict) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    s3._write_json_atomic(ckpt_dir / "run_signature.json", signature)


def check_run_signature(ckpt_dir: Path, signature: dict) -> dict:
    """Return the checkpoint's inference signature, allowing only recorded v1 script hashes."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "run_signature.json"
    if not path.exists():
        existing = sorted(p.name for p in ckpt_dir.glob("*.jsonl") if p.stat().st_size > 0)
        if existing:
            raise RuntimeError(f"checkpoint has rows but no signature: {existing}")
        write_run_signature(ckpt_dir, signature)
        return dict(signature)
    old = json.loads(path.read_text(encoding="utf-8"))
    if old == signature:
        return old
    old_config = {k: v for k, v in old.items() if k != "script_sha256"}
    new_config = {k: v for k, v in signature.items() if k != "script_sha256"}
    if old.get("script_sha256") in LEGACY_SCRIPT_SHA256 and old_config == new_config:
        return old
    raise RuntimeError(f"checkpoint belongs to a different run: {old} != {signature}")


def load_checkpoint(ckpt_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(ckpt_dir.glob("*.jsonl")):
        raw = path.read_bytes()
        lines = raw.splitlines(keepends=True)
        offset = 0
        for line_number, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped:
                offset += len(line)
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if any(later.strip() for later in lines[line_number:]):
                    raise ValueError(
                        f"malformed non-trailing checkpoint record at {path}:{line_number}") from exc
                # A killed writer may leave one truncated trailing record. Remove it
                # before a resume appends another JSON line to the same file.
                with path.open("r+b") as handle:
                    handle.truncate(offset)
                    handle.flush()
                    os.fsync(handle.fileno())
                break
            rows.append(row)
            offset += len(line)
        else:
            if raw and not raw.endswith((b"\n", b"\r")):
                with path.open("ab") as handle:
                    handle.write(b"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
    return sorted(rows, key=lambda r: (str(r.get("split") or r.get("dataset") or ""),
                                       int(r.get("idx", 0)), str(r.get("key") or "")))


def _assembly_complete(rows: list[dict]) -> bool:
    """Top-level completeness for report assembly; an empty checkpoint is incomplete."""
    if not rows:
        return False
    counts = {}
    for row in rows:
        split = str(row.get("split") or row.get("dataset") or "")
        counts[split] = counts.get(split, 0) + 1
    full_counts = {split: expected for split, _filename, expected in SPLITS}
    if not set(counts) <= (set(full_counts) | {"paced22"}):
        return False
    if any(split in counts for split in full_counts):
        if counts.get("paced22", 0) not in (0, 22):
            return False
        return all(counts.get(split, 0) == expected for split, expected in full_counts.items())
    return counts == {"paced22": 22}


def oasr_cer_per_utterance(reference: str, hypothesis: str) -> dict:
    """OASR-normalized grapheme error counts; not an official OASR column."""
    eu = ec._oasr_eval_utils()
    ref = eu.split_characters(eu._normalize(str(reference), "en"))
    hyp = eu.split_characters(eu._normalize(str(hypothesis), "en"))
    counts = eu.edit_distance(ref, hyp, merge_compounds=False)
    n = int(counts["ref_len"])
    sub, dele, ins = int(counts["sub"]), int(counts["del"]), int(counts["ins"])
    edits = int(counts["total"])
    return {"S": sub, "D": dele, "I": ins, "H": n - sub - dele, "N": n,
            "edits": edits, "cer": edits / n if n else None}


def _pool_oasr_cer(rows: list[dict]) -> dict:
    totals = {k: sum(int(r[k]) for r in rows) for k in ("S", "D", "I", "H", "N")}
    if totals["N"] == 0:
        raise ValueError("OASR CER undefined: zero normalized reference characters")
    edits = totals["S"] + totals["D"] + totals["I"]
    per = [float(r["cer"]) for r in rows if r.get("cer") is not None]
    return {
        "scorer": "oasr_normalized_cer",
        "implementation": "EnglishTextNormalizer + kaldialign.edit_distance(graphemes, merge_compounds=False)",
        "normalizer_revision": ec.OASR_NORMALIZER_REVISION,
        "official_oasr_leaderboard_column": False,
        "pooled_cer": edits / totals["N"],
        "pooled_cer_percent": 100.0 * edits / totals["N"],
        "macro_utt_cer_percent": 100.0 * sum(per) / len(per) if per else None,
        **totals, "edits": edits, "n_utts": len(rows),
    }


def _without_utterances(metric: dict) -> dict:
    return {k: v for k, v in metric.items() if k != "utterances"}


def score_accuracy(rows: list[dict], text_field: str) -> dict:
    refs = [str(r["ref"]) for r in rows]
    hyps = [str(r.get(text_field) or "") for r in rows]
    cer_rows = [oasr_cer_per_utterance(ref, hyp) for ref, hyp in zip(refs, hyps)]
    legacy = flb._metrics(rows, text_field, flb.get_whisper_normalizer())
    return {
        "oasr": _without_utterances(ec.oasr_wer(refs, hyps, crosscheck=True)),
        "oasr_cer": _pool_oasr_cer(cer_rows),
        "hf_wer": _without_utterances(ec.hf_wer(refs, hyps)),
        "whisper_proxy": legacy["whisper_wer"],
        "frost": legacy["frost"],
    }


def _merge_survival(rows: list[dict]) -> dict:
    by_horizon = {}
    for h in range(6):
        matched = n = 0
        for row in rows:
            cell = (row.get("preview_survival") or {}).get("by_horizon", {}).get(str(h), {})
            matched += int(cell.get("matched") or 0)
            n += int(cell.get("n") or 0)
        by_horizon[str(h)] = {"matched": matched, "n": n,
                              "survival": matched / n if n else None}
    return {"by_horizon": by_horizon, "pooled": dict(by_horizon["0"])}


def _encoder_timer_includes_decode(row: dict) -> bool:
    explicit = row.get("encoder_timer_includes_decode")
    if explicit is not None:
        return bool(explicit)
    # v1 unpaced enc.feed_mel/finish timers enclose stream.process(); paced timers do not.
    return row.get("split") != "paced22"


def summarize_timing_and_preview(rows: list[dict]) -> dict:
    fields = ("audio_s", "wall_s", "mel_s", "enc_s", "dec_s", "preview_decode_s", "refine_s")
    out = {name: round(sum(float(r.get(name) or 0.0) for r in rows), 6) for name in fields}
    audio = out["audio_s"]
    nested = [_encoder_timer_includes_decode(r) for r in rows]
    if all(nested):
        streaming = out["mel_s"] + out["enc_s"]
    elif not any(nested):
        streaming = out["mel_s"] + out["enc_s"] + out["dec_s"] + out["preview_decode_s"]
    else:
        streaming = sum(
            float(r.get("mel_s") or 0.0) + float(r.get("enc_s") or 0.0)
            + (0.0 if include else float(r.get("dec_s") or 0.0) + float(r.get("preview_decode_s") or 0.0))
            for r, include in zip(rows, nested))
    asr_only = streaming + out["refine_s"] - out["mel_s"]
    total = streaming + out["refine_s"]
    out.update({
        "streaming_compute_s": round(streaming, 6),
        "asr_only_compute_s": round(asr_only, 6),
        "total_compute_s": round(total, 6),
        "compute_rtf_streaming": streaming / audio if audio else None,
        "compute_rtf_asr_only": asr_only / audio if audio else None,
        "compute_rtf_total": total / audio if audio else None,
        "eos_refine_rtf": out["refine_s"] / audio if audio else None,
        "wall_audio_ratio": out["wall_s"] / audio if audio else None,
    })
    preview_lags = [float(x) for r in rows for x in (r.get("preview_lags_s") or [])]
    stable_lags = [float(x) for r in rows for x in (r.get("stable_lags_s") or [])]
    first_preview = [float(r["first_preview_s"]) for r in rows if r.get("first_preview_s") is not None]
    first_commit = [float(r["first_commit_s"]) for r in rows if r.get("first_commit_s") is not None]
    preview_frames = sum(int((r.get("preview_frame_counts") or {}).get("preview_frames") or 0) for r in rows)
    next_core_frames = sum(int((r.get("preview_frame_counts") or {}).get("next_core_frames") or 0) for r in rows)
    revisions = {
        "visible_snapshots": sum(int((r.get("visible_revisions") or {}).get("visible_snapshots") or 0) for r in rows),
        "changed_snapshots": sum(int((r.get("visible_revisions") or {}).get("changed_snapshots") or 0) for r in rows),
        "retracted_words": sum(int((r.get("visible_revisions") or {}).get("retracted_words") or 0) for r in rows),
        "previous_visible_words": sum(int((r.get("visible_revisions") or {}).get("previous_visible_words") or 0) for r in rows),
    }
    revisions["visible_word_retraction_rate"] = (
        revisions["retracted_words"] / revisions["previous_visible_words"]
        if revisions["previous_visible_words"] else None)
    out["stable_model_clock_lag"] = s3.numeric_stats(stable_lags)
    out["first_preview"] = s3.numeric_stats(first_preview)
    out["first_commit"] = s3.numeric_stats(first_commit)
    out["preview"] = {
        "alignment_clock": "model_clock", "gate_eligible": False,
        "event_count": sum(int(r.get("preview_event_count") or 0) for r in rows),
        "token_count": len(preview_lags),
        "empty_event_count": sum(int(r.get("preview_empty_event_count") or 0) for r in rows),
        "lag_stats": s3.numeric_stats(preview_lags),
        "survival": _merge_survival(rows),
        "encoder_frame_coverage": {
            "preview_frames": preview_frames, "next_core_frames": next_core_frames,
            "fraction": preview_frames / next_core_frames if next_core_frames else None,
        },
        "visible_revisions": revisions,
        "preview_word_wer": None,
        "preview_word_wer_reason": "no independent acoustic word timeline; survival is not WER",
    }
    return out


def _preview_row_fields(events: list[dict], committed: list[dict], trace: list[dict]) -> dict:
    preview_lags = [float(t["lag_s"]) for e in events for t in e.get("tokens", [])]
    stable_lags = [float(t["lag_s"]) for e in committed for t in e.get("tokens", [])]
    first_preview = [float(e["event_wall_s"]) for e in events if str(e.get("text") or "").strip()]
    first_commit = [float(e["event_wall_s"]) for e in committed if e.get("tokens")]
    return {
        "preview_survival": lp.preview_survival(events, trace),
        "preview_lags_s": preview_lags,
        "stable_lags_s": stable_lags,
        "first_preview_s": min(first_preview) if first_preview else None,
        "first_commit_s": min(first_commit) if first_commit else None,
        "preview_event_count": len(events),
        "preview_empty_event_count": sum(not e.get("tokens") for e in events),
        "preview_frame_counts": {
            "preview_frames": sum(max(0, int(e["encoder_end"]) - int(e["encoder_start"])) for e in events),
            "next_core_frames": sum(max(0, int(e["next_core_end"]) - int(e["next_core_start"])) for e in events),
        },
        "visible_revisions": dsp.visible_revision_metrics([{"preview_events": events}]),
    }


def _score_row(row: dict) -> dict:
    ref = str(row["ref"])
    row["oasr_stable"] = ec.oasr_wer_per_utterance(ref, row["hypothesis"])
    row["oasr_final"] = ec.oasr_wer_per_utterance(ref, row["final_hypothesis"])
    row["cer_stable"] = oasr_cer_per_utterance(ref, row["hypothesis"])
    row["cer_final"] = oasr_cer_per_utterance(ref, row["final_hypothesis"])
    return row


def run_unpaced_devl(enc, tdt_dec, sess, audio: np.ndarray, *, split: str, idx: int,
                     ref: str, audio_decode_s: float = 0.0) -> dict:
    t0 = time.perf_counter()
    mel0 = time.perf_counter()
    raw = np.ascontiguousarray(e1a._raw_logmel(audio), dtype=np.float32)
    mel_s = time.perf_counter() - mel0
    duration_s = float(len(audio)) / 16000.0
    key = f"{split}:{int(idx)}"
    enc.reset()
    tdt = se.IncrementalTDT(tdt_dec, collect_join_stats=True)
    recorder = s3.JoinStatsRecorder()
    recorder.install(tdt)
    stream = DualStateEventStream(tdt, recorder, key)
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(8, 6)
    enc_s = 0.0

    def consume(chunks, fed_s: float, *, terminal: bool = False) -> None:
        for ch in chunks:
            lo = int(ch.pos_core)
            hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(ch.core))
            ch.raw_mel_max = float(np.max(raw[:, lo:hi])) if hi > lo else None
        stream.process(chunks, event_wall_s=fed_s,
                       t_expected=int(enc.T_expected) if terminal else None)

    for pos in range(0, int(raw.shape[1]), 10):
        normalized = norm.update(raw[:, pos:pos + 10])
        if normalized.shape[1]:
            t = time.perf_counter()
            consume(enc.feed_mel(normalized), min(duration_s, (pos + 10) * 0.01))
            enc_s += time.perf_counter() - t
    tail = norm.flush()
    if tail.shape[1]:
        t = time.perf_counter()
        consume(enc.feed_mel(tail), duration_s)
        enc_s += time.perf_counter() - t
    t = time.perf_counter()
    consume(enc.finish(), duration_s, terminal=True)
    enc_s += time.perf_counter() - t
    stream.finish(event_wall_s=duration_s, t_expected=int(enc.T_expected))
    stable_text = tdt.text
    collapse = e2e._collapse_fields(stream.chunks, stable_text)

    ref0 = time.perf_counter()
    u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
    rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
    final_text = str(rs["text"])
    refine_s = time.perf_counter() - ref0
    wall_s = time.perf_counter() - t0
    row = {
        "idx": int(idx), "key": key, "split": split, "dataset": split,
        "ref": str(ref), "audio_s": duration_s, "raw_mel_frames": int(raw.shape[1]),
        "hypothesis": stable_text, "final_hypothesis": final_text,
        "z1_stock": bool(collapse["collapse_flagged"]),
        "empty": bool(collapse["empty"]), "loop_4gram": bool(collapse["loop_4gram"]),
        "final_empty": not bool(final_text.strip()),
        "final_loop_4gram": bool(e2e._loop_4gram(final_text)),
        "collapse_reasons": list(collapse["collapse_reasons"]),
        "mel_s": round(mel_s, 6), "audio_decode_s": round(float(audio_decode_s), 6),
        "encoder_timer_includes_decode": True,
        "enc_s": round(enc_s, 6), "dec_s": round(float(stream.stable_decode_s), 6),
        "preview_decode_s": round(float(stream.preview_decode_s), 6),
        "refine_s": round(refine_s, 6), "single_shot_s": round(float(rs["refine_s"]), 6),
        "wall_s": round(wall_s, 6),
        "n_tokens_stable": len(tdt.trace), "n_tokens_final": len(rs.get("trace") or []),
    }
    row.update(_preview_row_fields(list(stream.preview_events), list(stream.committed_events), tdt.trace))
    return _score_row(row)


def run_paced22(enc, tdt_dec, sess, items_by_key: dict, keys: list[str]) -> list[dict]:
    cfg = s3.GeometryConfig(name=MODE, role="evaluation", core_q=8, lookahead=6,
                            halo="mean", description="Full DEVL paced22")
    rows = []
    for idx, key in enumerate(keys):
        item = items_by_key[key]
        raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
        adapter = s2fc._AlignedDualStateAdapter(
            enc, tdt_dec, cfg, raw, segment_id=key, norm_q=8, norm_a=6, chunk0_a=6)
        try:
            trow = paced.run_paced_utterance(
                adapter, raw, key=key, dataset="paced22", config=MODE,
                rate=1.0, feed_ms=100.0, clock=paced.MonotonicClock(),
                measurement_label="MEASURED", source_dur_s=float(item.get("dur_s") or 0.0),
                row_id=f"paced22:{key}:{MODE}")
        finally:
            adapter.restore()
        stable_text = str(trow["committed_text"])
        collapse = e2e._collapse_fields(adapter.chunks, stable_text)
        ref0 = time.perf_counter()
        u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
        rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
        final_text = str(rs["text"])
        refine_s = time.perf_counter() - ref0
        enc_s, dec_s = s3.chunk_work_seconds(trow["chunks"])
        row = {
            "idx": idx, "key": key, "split": "paced22", "dataset": "paced22",
            "ref": str(item["ref"]), "audio_s": float(trow["dur_s"]),
            "raw_mel_frames": int(raw.shape[1]),
            "hypothesis": stable_text, "final_hypothesis": final_text,
            "z1_stock": bool(collapse["collapse_flagged"]),
            "empty": bool(collapse["empty"]), "loop_4gram": bool(collapse["loop_4gram"]),
            "final_empty": not bool(final_text.strip()),
            "final_loop_4gram": bool(e2e._loop_4gram(final_text)),
            "collapse_reasons": list(collapse["collapse_reasons"]),
            "mel_s": 0.0, "audio_decode_s": 0.0,
            "encoder_timer_includes_decode": False,
            "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
            "preview_decode_s": round(float(adapter.preview_decode_s), 6),
            "refine_s": round(refine_s, 6), "single_shot_s": round(float(rs["refine_s"]), 6),
            "wall_s": round(float(trow["wall_s"]) + refine_s, 6),
            "paced_work_s": round(float(trow["compute_s"]) + refine_s, 6),
            "late_feed_count": int(trow["late_feed_count"]),
            "n_tokens_stable": len(adapter.tdt.trace), "n_tokens_final": len(rs.get("trace") or []),
        }
        row.update(_preview_row_fields(list(adapter.preview_events), list(adapter.committed_events), adapter.tdt.trace))
        rows.append(_score_row(row))
        print(f"[devl:p22] {idx + 1}/{len(keys)} {key} fp={row['first_preview_s']} "
              f"stable={row['oasr_stable']['edits']} final={row['oasr_final']['edits']} "
              f"eos={refine_s:.3f}s", flush=True)
    return rows


def _summarize_split(rows: list[dict]) -> dict:
    return {
        "n_clips": len(rows),
        "stable": score_accuracy(rows, "hypothesis"),
        "final": score_accuracy(rows, "final_hypothesis"),
        "timing_and_preview": summarize_timing_and_preview(rows),
        "safety": {
            "z1_stock": sum(bool(r["z1_stock"]) for r in rows),
            "stable_empty": sum(bool(r["empty"]) for r in rows),
            "stable_loop_4gram": sum(bool(r["loop_4gram"]) for r in rows),
            "final_empty": sum(bool(r["final_empty"]) for r in rows),
            "final_loop_4gram": sum(bool(r["final_loop_4gram"]) for r in rows),
        },
        "paired_regressions": {
            "final_worse_clips": sum(int(r["oasr_final"]["edits"]) > int(r["oasr_stable"]["edits"]) for r in rows),
            "final_better_clips": sum(int(r["oasr_final"]["edits"]) < int(r["oasr_stable"]["edits"]) for r in rows),
            "same_clips": sum(int(r["oasr_final"]["edits"]) == int(r["oasr_stable"]["edits"]) for r in rows),
            "edit_delta_final_minus_stable": sum(int(r["oasr_final"]["edits"]) - int(r["oasr_stable"]["edits"]) for r in rows),
        },
    }


def load_cached_rawmel_items(cache_dir: Path, name: str) -> dict[str, dict]:
    """Read an existing raw-mel NPZ/meta pair without audio files or cache writes."""
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / f"rawmels_{name}_meta.json"
    npz_path = cache_dir / f"rawmels_{name}.npz"
    if not meta_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"missing cached raw-mel pair for {name}: {meta_path} / {npz_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    items = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for i, m in enumerate(meta):
            array_key = f"mel_{i}"
            if array_key not in z:
                raise KeyError(f"{npz_path} is missing {array_key} for {m.get('key')}")
            items[str(m["key"])] = {
                **m, "raw_mel": np.ascontiguousarray(z[array_key], dtype=np.float32),
                "is_normalized": False,
            }
    return items


def _load_paced22_cached(split_json: Path) -> tuple[dict[str, dict], list[str]]:
    manifest = json.loads(Path(split_json).read_text(encoding="utf-8"))
    libri_first10 = [f"{sp}:{int(idx)}" for sp, idx in
                     manifest["locked_eval"]["libri90"]["pairs"][:10]]
    keys = [k for k, _sp, _idx in fle.CANARY_PAIRS] + libri_first10
    items = {}
    for name in ("canaries", "libri90"):
        items.update(load_cached_rawmel_items(s3.TMP / "wave15", name))
    missing = [k for k in keys if k not in items]
    if missing:
        raise KeyError(f"paced22 cached raw-mels are missing keys: {missing}")
    return items, keys


def _model_signature(model_dir: Path, ckpt_tag: str) -> dict:
    paths = se.resolve_model_paths(model_dir)
    return {
        "schema": "frost.full_libri_devl_eval.v1",
        "mode": MODE, "core_q": 8, "lookahead": 6, "chunk0_a": 6,
        "normalizer": "running_aligned_Q8_A6", "halo": "mean",
        "left_cache": 128, "cache_window": 128,
        "graph_opts": list(s3.GRAPH_OPTS), "eos": "always_single_shot_utterance_norm_batch_tdt",
        "threads": 2, "ort_version": s3._installed_ort_version(),
        "encoder_sha256": _sha256_file(Path(paths.encoder)),
        "joiner_sha256": _sha256_file(Path(paths.joiner)),
        "script_sha256": _script_sha256(), "checkpoint_tag": ckpt_tag,
    }


def _write_summary(out_path: Path, signature: dict, rows: list[dict], *, complete: bool,
                   inference_signature: dict | None = None) -> dict:
    by_split = {}
    for split, _filename, expected in SPLITS:
        part = [r for r in rows if r.get("split") == split]
        if part:
            by_split[split] = _summarize_split(part)
            by_split[split]["expected_clips"] = expected
            by_split[split]["complete"] = len(part) == expected
    paced_rows = [r for r in rows if r.get("split") == "paced22"]
    if paced_rows:
        by_split["paced22"] = _summarize_split(paced_rows)
        by_split["paced22"]["expected_clips"] = 22
        by_split["paced22"]["complete"] = len(paced_rows) == 22
    doc = {
        "schema": SUMMARY_SCHEMA,
        "inference_schema": "frost.full_libri_devl_eval.v1",
        "evidence_label": "MEASURED",
        "mode": MODE,
        "complete": complete,
        "timing_revision": TIMING_REVISION,
        "run_signature": signature,
        "inference_run_signature": inference_signature or signature,
        "primary_scorer": "hf_open_asr_leaderboard",
        "scorer_notes": {
            "oasr_wer": "EnglishTextNormalizer + kaldialign merge_compounds=True; pooled micro",
            "oasr_cer": "Same OASR normalizer + kaldialign over graphemes; component diagnostic, not an official OASR column",
            "raw_hf": "jiwer.process_words + wer_default; separate diagnostic only",
            "latency": "model_clock; gate_eligible=false; no independent acoustic alignment",
        },
        "splits": by_split,
        "checkpoint_rows": len(rows),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    s3._write_json_atomic(out_path, s3.to_jsonable(doc))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("full", "paced", "assemble"), default="full")
    ap.add_argument("--splits", default="test-clean,test-other")
    ap.add_argument("--limit", type=int, default=None, help="Per-split utterance limit for smoke only")
    ap.add_argument("--model-dir", default=r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--ckpt-dir", default=str(s3.TMP / "frost_full_libri_devl" / "ckpt"))
    ap.add_argument("--out-json", default=str(ROOT / "results" / "frost_full_libri_devl_eval.json"))
    ap.add_argument("--lock-max-wait", type=float, default=120.0)
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args(argv)
    if s3._installed_ort_version() != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {s3._installed_ort_version()}")
    ckpt_dir = Path(args.ckpt_dir).resolve()
    out_path = Path(args.out_json).resolve()
    signature = _model_signature(Path(args.model_dir).resolve(), ckpt_dir.name)
    source_signature = check_run_signature(ckpt_dir, signature)
    existing = load_checkpoint(ckpt_dir)
    done = {(str(r.get("split")), int(r.get("idx"))) for r in existing if r.get("split") != "paced22"}
    paced_done = {str(r.get("key")) for r in existing if r.get("split") == "paced22"}

    if args.stage == "assemble":
        complete = _assembly_complete(existing)
        doc = _write_summary(out_path, signature, existing, complete=complete,
                             inference_signature=source_signature)
        print(json.dumps({"rows": len(existing), "out": str(out_path),
                          "splits": list(doc["splits"]), "complete": complete}, indent=2), flush=True)
        return 0

    model_dir = Path(args.model_dir).resolve()
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    t0 = time.perf_counter()
    new_rows = []
    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        sess = se.build_encoder_session(
            enc_path, lookahead_q=8, threads=2, cache_dir=None,
            verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        enc = e1a.LookaheadEncoder(
            sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
            conv_halo="mean")
        try:
            if args.stage == "full":
                wanted = {x.strip() for x in args.splits.split(",") if x.strip()}
                for split, filename, expected in SPLITS:
                    if split not in wanted:
                        continue
                    parquet_path = flb.libri_dir() / filename
                    pending = []
                    for idx, _id, raw_audio, ref in flb._iter_parquet(parquet_path, []):
                        if args.limit is not None and idx >= args.limit:
                            break
                        if (split, int(idx)) not in done:
                            pending.append((idx, raw_audio, ref))
                    print(f"[devl:full] {split}: pending={len(pending)} resumed={len(done)}", flush=True)
                    ckpt_path = ckpt_dir / f"{split}.jsonl"
                    with ckpt_path.open("a", encoding="utf-8") as f:
                        for n, (idx, raw_audio, ref) in enumerate(pending, 1):
                            d0 = time.perf_counter()
                            audio = flb._decode_audio(raw_audio)
                            decode_s = time.perf_counter() - d0
                            row = run_unpaced_devl(enc, tdt_dec, sess, audio,
                                                   split=split, idx=idx, ref=ref,
                                                   audio_decode_s=decode_s)
                            line = json.dumps(s3.to_jsonable(row), ensure_ascii=False)
                            f.write(line + "\n")
                            f.flush()
                            new_rows.append(row)
                            if n % args.progress_every == 0 or n == len(pending):
                                print(f"[devl:full] {split} {n}/{len(pending)} idx={idx} "
                                      f"stable={row['oasr_stable']['edits']} final={row['oasr_final']['edits']} "
                                      f"wall={row['wall_s']:.2f}s", flush=True)
            else:
                items_by_key, ds_keys = _load_paced22_cached(Path(args.split_json).resolve())
                keys = [k for k in ds_keys if k not in paced_done]
                if args.limit is not None:
                    keys = keys[:args.limit]
                print(f"[devl:p22] pending={len(keys)} resumed={len(paced_done)}", flush=True)
                rows = run_paced22(enc, tdt_dec, sess, items_by_key, keys)
                with (ckpt_dir / "paced22.jsonl").open("a", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(s3.to_jsonable(row), ensure_ascii=False) + "\n")
                        f.flush()
                        new_rows.append(row)
        finally:
            del enc, tdt_dec, sess
            gc.collect()

    all_rows = load_checkpoint(ckpt_dir)
    complete = args.limit is None and _assembly_complete(all_rows)
    _write_summary(out_path, signature, all_rows, complete=complete,
                   inference_signature=source_signature)
    peak = round(float(getattr(psutil.Process().memory_info(), "peak_wset",
                               psutil.Process().memory_info().rss)) / 1024 ** 2, 2)
    print(f"DEVL_EVAL_WRITTEN {out_path} new={len(new_rows)} total={len(all_rows)} "
          f"wall_s={time.perf_counter() - t0:.1f} peak_rss_mb={peak} complete={complete}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
