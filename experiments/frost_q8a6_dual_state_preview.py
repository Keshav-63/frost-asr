#!/usr/bin/env python3
"""Q8/A6 same-model lookahead preview validation (no training)."""
from __future__ import annotations

import argparse
import copy
import difflib
import functools
import json
import math
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import exp1a_lookahead as e1a
from experiments import wave17_step3_small_e_baseline as s3
from frost.stream import lookahead_preview as lp


class DualStatePreviewAdapter(s3.TinyRawMelAdapter):
    """Stable Step-3 stream plus isolated, display-only lookahead events."""

    def __init__(self, encoder, tdt_decoder, cfg, raw_mel: np.ndarray, *, segment_id="segment"):
        if not isinstance(encoder, e1a.LookaheadEncoder):
            raise TypeError("DualStatePreviewAdapter requires exp1a_lookahead.LookaheadEncoder")
        self.segment_id = str(segment_id)
        self.preview_events: list[dict] = []
        self.committed_events: list[dict] = []
        self.finalized_events: list[dict] = []
        self.preview_decode_s = 0.0
        self.t_expected = (int(raw_mel.shape[1]) + s3.se.SUBSAMPLE - 1) // s3.se.SUBSAMPLE
        super().__init__(encoder, tdt_decoder, cfg, raw_mel)

    def reset(self, timeline) -> None:
        super().reset(timeline)
        self.preview_events = []
        self.committed_events = []
        self.finalized_events = []
        self.preview_decode_s = 0.0

    def _consume(self, chunks) -> None:
        for ch in chunks:
            # Stable core and its timeline event are always completed first.
            super()._consume([ch])
            stable_wall_s = float(self.timeline.clock.now()) - float(self.timeline.start_abs)
            committed_tokens = []
            for source in ch.tokens:
                token = copy.deepcopy(dict(source))
                token["lag_s"] = stable_wall_s - float(token["t_s"])
                committed_tokens.append(token)
            self.committed_events.append({
                "event_type": "words_committed", "segment_id": self.segment_id,
                "revision": int(ch.chunk), "revisable": False,
                "text": self.tdt.text, "visible_text": self.tdt.text,
                "tokens": committed_tokens, "event_wall_s": stable_wall_s,
                "alignment_clock": "model_clock", "gate_eligible": False,
            })
            if not hasattr(ch, "lookahead_frames"):
                raise RuntimeError(f"missing lookahead capture on chunk {getattr(ch, 'chunk', '?')}")
            batch = lp.speculate_lookahead(
                self.tdt, ch.lookahead_frames, chunk_index=int(ch.chunk),
                emitted_before=int(ch.emitted_before + ch.core), join_recorder=self.join_recorder)
            event_wall_s = float(self.timeline.clock.now()) - float(self.timeline.start_abs)
            event = lp.build_preview_event(
                self.segment_id, int(ch.chunk), batch.tokens,
                encoder_start=int(ch.emitted_before + ch.core),
                encoder_end=int(ch.emitted_before + ch.T_new),
                next_core_start=int(ch.emitted_after),
                next_core_end=min(int(ch.emitted_after + self.cfg.core_q), self.t_expected),
                event_wall_s=event_wall_s)
            committed_text = self.tdt.text
            event.update({
                "committed_text": committed_text, "preview_text": event["text"],
                "visible_text": " ".join(x for x in (committed_text, event["text"]) if x).strip(),
            })
            self.preview_events.append(event)
            self.preview_decode_s += float(batch.decode_s)

    def finish(self) -> None:
        super().finish()
        event_wall_s = float(self.timeline.clock.now()) - float(self.timeline.start_abs)
        self.finalized_events.append({
            "event_type": "segment_finalized", "segment_id": self.segment_id,
            "revision": len(self.preview_events), "revisable": False,
            "text": self.tdt.text, "visible_text": self.tdt.text,
            "final_token_count": len(self.tdt.trace), "event_wall_s": event_wall_s,
            "alignment_clock": "model_clock", "gate_eligible": False,
        })


def evaluate_preview_item(encoder, tdt_decoder, session, raw_mel: np.ndarray, item: dict,
                          cfg: s3.GeometryConfig, wn, *, baseline_by_key: dict[str, dict],
                          clock=None) -> dict:
    """Evaluate through stock Step-3 pacing, then attach isolated preview evidence."""
    holder = {}

    def factory(enc, tdt, geometry, raw):
        adapter = DualStatePreviewAdapter(
            enc, tdt, geometry, raw, segment_id=str(item["key"]))
        holder["adapter"] = adapter
        return adapter

    row = s3.evaluate_paced_item(
        encoder, tdt_decoder, session, raw_mel, item, cfg, wn,
        clock=clock, adapter_factory=factory)
    key = str(item["key"])
    if key not in baseline_by_key:
        raise KeyError(f"saved Q8/A6 baseline has no row for {key}")
    adapter = holder["adapter"]
    events = list(adapter.preview_events)
    row.update({
        "preview_events": events,
        "committed_events": list(adapter.committed_events),
        "finalized_events": list(adapter.finalized_events),
        "preview_decode_s": round(float(adapter.preview_decode_s), 6),
        "preview_survival": lp.preview_survival(events, row["trace"]),
        "preview_measurement_label": "MEASURED",
        "preview_alignment_clock": "model_clock",
        "preview_gate_eligible": False,
        "final_identity": lp.final_identity(row, baseline_by_key[key]),
    })
    return row


# ---------------------------------------------------------------------------
# Resumable dev_screen validation runner
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "frost_q8a6_dual_state_preview.json"
DEFAULT_SMOKE_OUT = ROOT / "results" / "frost_q8a6_dual_state_preview_smoke.json"
DEFAULT_BASELINE = ROOT / "results" / "wave17_step3_q8a6_paced.json"
DEFAULT_BASELINE_ROWS = s3.TMP / "wave17" / "step3_q8a6_paced_ckpt" / "rows.jsonl"
DEFAULT_CKPT = s3.TMP / "frost_dual_state_preview" / "ckpt"
CONFIG_NAME = "q8a6"
PREVIEW_CONTRACT_VERSION = 1


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-only", action="store_true",
                    help="run only the longest dev_screen row; required before the full run")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--smoke-json", default=str(DEFAULT_SMOKE_OUT),
                    help="smoke artifact used to authorize a full run; match a custom smoke --out-json")
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--split-seed", type=int, default=s3.DEFAULT_SPLIT_SEED)
    ap.add_argument("--baseline-json", default=str(DEFAULT_BASELINE))
    ap.add_argument("--baseline-rows-jsonl", default=str(DEFAULT_BASELINE_ROWS))
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT))
    ap.add_argument("--cache-dir", default=str(s3.DEFAULT_CACHE_ROOT))
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--threads", type=int, default=s3.REQUIRED_THREADS)
    ap.add_argument("--lock-max-wait", type=float, default=None)
    return ap.parse_args(argv)


def load_frozen_split(path) -> dict:
    """Load the previously validated split without rebuilding retired metadata."""
    path = Path(path)
    if not path.exists():
        raise s3.SplitDisciplineError(f"frozen split manifest is required but missing: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        dev = manifest["splits"]["dev_screen"]
        manifest["split_book"]
    except Exception as exc:
        raise s3.SplitDisciplineError(f"invalid frozen split {path}: {exc}") from exc
    pairs = [s3.normalize_pair(pair) for pair in dev]
    clean = sum(split == "test-clean" for split, _ in pairs)
    other = sum(split == "test-other" for split, _ in pairs)
    if manifest.get("disjoint") is not True or len(pairs) != 30 or (clean, other) != (20, 10):
        raise s3.SplitDisciplineError(
            f"frozen split fails disjoint/dev_screen contract: disjoint={manifest.get('disjoint')} "
            f"rows={len(pairs)} clean={clean} other={other}")
    manifest["loaded_from"] = str(path)
    return manifest


def load_baseline_rows(baseline_path, rows_jsonl_path) -> dict[str, dict]:
    """Load full baseline traces; compact result JSON alone cannot prove frame identity."""
    rows_jsonl_path = Path(rows_jsonl_path)
    if rows_jsonl_path.exists():
        rows = [json.loads(line) for line in rows_jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    else:
        payload = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        rows = payload["summary"]["rows"]
    if not rows or any(not row.get("trace") for row in rows):
        raise RuntimeError(
            f"full baseline frame traces are required; compact JSON has none and checkpoint is "
            f"missing/incomplete: {rows_jsonl_path}")
    return {str(row["key"]): row for row in rows}


def select_smoke_item(items):
    if not items:
        raise ValueError("cannot select a smoke row from an empty dev_screen")
    return max(items, key=lambda item: float(item.get("dur_s") or 0.0))


def preview_checkpoint_signature(*, manifest: dict, model_fingerprint: dict,
                                 baseline_sha256: str) -> dict:
    return s3.to_jsonable({
        "schema": "frost.q8a6_dual_state_preview.v1", "phase": "paced_preview",
        "preview_contract_version": PREVIEW_CONTRACT_VERSION,
        "model_fingerprint": model_fingerprint, "baseline_sha256": str(baseline_sha256),
        "config": CONFIG_NAME, "core_q": 8, "lookahead": 6, "E": 14,
        "threads": s3.REQUIRED_THREADS, "graph_opts": list(s3.GRAPH_OPTS),
        "normalizer": s3.NORMALIZER_KIND, "L": s3.BASELINE_L, "W": s3.BASELINE_W,
        "rate": s3.RATE, "feed_ms": s3.FEED_MS,
        "dev_screen_pairs": manifest["splits"]["dev_screen"],
        "split_digest": s3.split_digest(manifest),
        "preview_semantics": "stable_core_then_snapshot_speculate_A6_restore_display_only",
        "scorer_contract": {"final": s3.PRIMARY_SCORER, "preview": "model_clock_survival_only"},
    })


def _pieces_text(tokens) -> str:
    return "".join(str(token["piece"]) for token in tokens).replace("▁", " ").strip()


def ensure_event_contract(row: dict) -> None:
    """Backfill stable/final events and visible snapshots, never preview capture."""
    chunks = list(row.get("chunks") or [])
    preview_events = list(row.get("preview_events") or [])
    trace = list(row.get("trace") or [])
    t_expected = int(row.get("T_expected") or (chunks[-1]["emitted_after"] if chunks else 0))
    committed_events = []
    stable_so_far = []
    for index, chunk in enumerate(chunks):
        before, after = int(chunk["emitted_before"]), int(chunk["emitted_after"])
        tokens = [copy.deepcopy(token) for token in trace
                  if before <= int(token["frame"]) < after]
        preview_wall = (float(preview_events[index]["event_wall_s"])
                        if index < len(preview_events) else 0.0)
        wall = float(chunk.get("visible_wall_s", preview_wall))
        for token in tokens:
            token["lag_s"] = wall - float(token["t_s"])
        stable_so_far.extend(tokens)
        stable_text = _pieces_text(stable_so_far)
        committed_events.append({
            "event_type": "words_committed", "segment_id": str(row["key"]),
            "revision": int(chunk["chunk"]), "revisable": False,
            "text": stable_text, "visible_text": stable_text,
            "tokens": tokens, "event_wall_s": wall,
            "alignment_clock": "model_clock", "gate_eligible": False,
        })
        if index < len(preview_events):
            event = preview_events[index]
            event["next_core_end"] = min(after + 8, t_expected)
            event["committed_text"] = stable_text
            event["preview_text"] = str(event.get("text") or "")
            event["visible_text"] = " ".join(
                part for part in (stable_text, event["preview_text"]) if part).strip()
    final_wall = (float(preview_events[-1]["event_wall_s"]) if preview_events
                  else (float(chunks[-1].get("visible_wall_s", 0.0)) if chunks else 0.0))
    final_text = str(row.get("hypothesis") or row.get("committed_text") or "")
    row["committed_events"] = committed_events
    row["finalized_events"] = [{
        "event_type": "segment_finalized", "segment_id": str(row["key"]),
        "revision": len(preview_events), "revisable": False,
        "text": final_text, "visible_text": final_text,
        "final_token_count": len(trace), "event_wall_s": final_wall,
        "alignment_clock": "model_clock", "gate_eligible": False,
    }]


def _capture_complete(row: dict) -> bool:
    chunks = list(row.get("chunks") or [])
    events = list(row.get("preview_events") or [])
    committed = list(row.get("committed_events") or [])
    finalized = list(row.get("finalized_events") or [])
    if not chunks or len(events) != len(chunks) or len(committed) != len(chunks) or len(finalized) != 1:
        return False
    if (finalized[0].get("event_type") != "segment_finalized"
            or finalized[0].get("text") != str(row.get("hypothesis") or "")):
        return False
    t_expected = int(row.get("T_expected") or chunks[-1]["emitted_after"])
    for chunk, event, committed_event in zip(chunks, events, committed):
        before = int(chunk["emitted_before"])
        core = int(chunk["core"])
        encoder_start = before + core
        encoder_end = before + int(chunk["T_new"])
        next_start = int(chunk["emitted_after"])
        next_end = min(next_start + 8, t_expected)
        try:
            event_wall = float(event["event_wall_s"])
            committed_wall = float(committed_event["event_wall_s"])
        except (KeyError, TypeError, ValueError):
            return False
        if not math.isfinite(event_wall) or not math.isfinite(committed_wall):
            return False
        if (event.get("event_type") != "preview_updated" or event.get("revisable") is not True
                or event.get("alignment_clock") != "model_clock" or event.get("gate_eligible") is not False
                or event.get("revision") != int(chunk["chunk"])
                or event.get("encoder_start") != encoder_start or event.get("encoder_end") != encoder_end
                or event.get("next_core_start") != next_start or event.get("next_core_end") != next_end
                or not isinstance(event.get("committed_text"), str)
                or not isinstance(event.get("preview_text"), str)
                or not isinstance(event.get("visible_text"), str)
                or committed_event.get("event_type") != "words_committed"
                or committed_event.get("revision") != int(chunk["chunk"])):
            return False
        for token in event.get("tokens", []):
            frame = int(token["frame"])
            local_j = frame - encoder_start
            expected_horizon = int(chunk["T_new"]) - core - 1 - local_j
            if (token.get("chunk_index") != int(chunk["chunk"])
                    or token.get("local_j") != local_j or token.get("horizon") != expected_horizon
                    or not 0 <= local_j < int(chunk["T_new"]) - core
                    or not encoder_start <= frame < encoder_end
                    or abs(float(token["t_s"]) - (frame + 1) * 0.08) > 1e-6
                    or abs(float(token["lag_s"]) - (event_wall - float(token["t_s"]))) > 1e-6):
                return False
    return True


def validate_smoke_artifact(smoke: dict, signature: dict, expected_key: str) -> bool:
    gates = smoke.get("gates") or {}
    rows = smoke.get("rows") or []
    return bool(
        smoke.get("complete") is True and smoke.get("verdict") == "PASS"
        and smoke.get("smoke_only") is True and smoke.get("error") is None
        and smoke.get("run_signature") == signature and smoke.get("smoke_key") == str(expected_key)
        and len(rows) == 1 and str(rows[0].get("key")) == str(expected_key)
        and gates.get("final_identity_all") is True
        and gates.get("preview_capture_complete") is True
        and gates.get("no_error") is True)


def visible_revision_metrics(rows) -> dict:
    snapshots = changed = retracted = denominator = 0
    for row in rows:
        events = list(row.get("preview_events") or [])
        snapshots += len(events)
        for previous, current in zip(events, events[1:]):
            old_text = str(previous.get("visible_text") or "")
            new_text = str(current.get("visible_text") or "")
            if old_text == new_text:
                continue
            changed += 1
            old_words, new_words = old_text.split(), new_text.split()
            denominator += len(old_words)
            matcher = difflib.SequenceMatcher(a=old_words, b=new_words, autojunk=False)
            for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
                if tag in ("delete", "replace"):
                    retracted += i2 - i1
    return {
        "visible_snapshots": snapshots, "changed_snapshots": changed,
        "retracted_words": retracted, "previous_visible_words": denominator,
        "visible_word_retraction_rate": (retracted / denominator if denominator else None),
        "definition": ("word-level SequenceMatcher deletes+replacements between consecutive full "
                       "visible preview snapshots / words in previous changed snapshots"),
    }


def _survival_pool(rows) -> dict:
    by_horizon = {}
    for horizon in range(6):
        matched = n = 0
        for row in rows:
            cell = (row.get("preview_survival") or {}).get("by_horizon", {}).get(str(horizon), {})
            matched += int(cell.get("matched") or 0)
            n += int(cell.get("n") or 0)
        by_horizon[str(horizon)] = {
            "matched": matched, "n": n, "survival": (matched / n if n else None)}
    return {"by_horizon": by_horizon, "pooled": dict(by_horizon["0"])}


def _preview_summary(rows) -> dict:
    events = [event for row in rows for event in row.get("preview_events", [])]
    lags = [float(token["lag_s"]) for event in events for token in event.get("tokens", [])]
    by_horizon = {}
    for horizon in range(6):
        values = [float(token["lag_s"]) for event in events for token in event.get("tokens", [])
                  if int(token["horizon"]) == horizon]
        by_horizon[str(horizon)] = s3.numeric_stats(values)
    preview_frames = sum(max(0, int(e["encoder_end"]) - int(e["encoder_start"])) for e in events)
    next_core_frames = sum(max(0, int(e["next_core_end"]) - int(e["next_core_start"])) for e in events)
    return {
        "alignment_clock": "model_clock", "gate_eligible": False,
        "event_count": len(events), "token_count": len(lags),
        "empty_event_count": sum(not event.get("tokens") for event in events),
        "lag_stats": s3.numeric_stats(lags), "lag_by_horizon": by_horizon,
        "survival": _survival_pool(rows),
        "preview_decode_s": round(sum(float(row.get("preview_decode_s") or 0.0) for row in rows), 6),
        "encoder_frame_coverage": {
            "preview_frames": preview_frames, "next_core_frames": next_core_frames,
            "fraction": (preview_frames / next_core_frames if next_core_frames else None),
        },
        "retraction_rate": visible_revision_metrics(rows)["visible_word_retraction_rate"],
        "visible_revisions": visible_revision_metrics(rows),
        "preview_word_wer": None,
        "preview_word_wer_reason": ("no independent frozen acoustic word timeline is integrated in this "
                                    "runner; LCS token survival is not preview WER"),
        "estimated_lag_claim": False,
    }


def assemble_validation_result(rows, *, expected_keys, smoke_only: bool, error=None,
                               phase_evidence=None, runtime=None, session_guard=None) -> dict:
    for row in rows:
        ensure_event_contract(row)
    rows = sorted(rows, key=lambda row: str(row["key"]))
    keys = [str(row["key"]) for row in rows]
    audio_s = sum(float(row.get("audio_s") or 0.0) for row in rows)
    compute_s = sum(float(row.get("compute_s") or 0.0) for row in rows)
    compute_rtf = compute_s / audio_s if audio_s > 0 else None
    stable_lags = [float(x) for row in rows for x in (row.get("latency") or {}).get("token_lags_s", [])]
    gates = {
        "row_count_complete": len(rows) == len(expected_keys) and set(keys) == set(expected_keys),
        "final_identity_all": bool(rows) and all((row.get("final_identity") or {}).get("passed") for row in rows),
        "preview_capture_complete": all(_capture_complete(row) for row in rows),
        "no_new_final_collapse": all(not row.get("empty") and not row.get("loop_4gram") for row in rows),
        "compute_rtf_le_0_20": compute_rtf is not None and compute_rtf <= 0.20,
        "no_error": error is None,
    }
    complete = all(gates.values())
    refs = [str(row.get("ref") or "") for row in rows]
    hyps = [str(row.get("hypothesis") or "") for row in rows]
    final_oasr = s3.eval_contract.oasr_wer(refs, hyps) if rows else None
    return s3.to_jsonable({
        "schema": "frost.q8a6_dual_state_preview.v1", "measurement_label": "MEASURED" if complete else "PARTIAL",
        "complete": complete, "verdict": "PASS" if complete else "FAIL", "error": error,
        "smoke_only": bool(smoke_only), "expected_keys": list(expected_keys), "rows_completed": len(rows),
        "selection_allowed": False, "locked_eval_allowed": False, "locked_eval_run": False,
        "primary_scorer": s3.PRIMARY_SCORER, "final_oasr": final_oasr,
        "audio_s": round(audio_s, 6), "compute_s": round(compute_s, 6),
        "compute_rtf": (round(compute_rtf, 6) if compute_rtf is not None else None),
        "stable_model_clock_lag": s3.numeric_stats(stable_lags),
        "preview": _preview_summary(rows), "gates": gates, "rows": rows,
        "phase_evidence": list(phase_evidence or []), "runtime": runtime or {},
        "session_guard": session_guard or {},
        "notes": [
            "Preview is revisable and separate from final committed output.",
            "Preview lag and survival use model-clock frame timestamps, not independent acoustic alignment.",
            "No locked evaluation was run or unlocked by this result.",
        ],
    })


def _paths(args, smoke_only: bool) -> s3.RunPaths:
    out = args.out_json or (DEFAULT_SMOKE_OUT if smoke_only else DEFAULT_OUT)
    return s3.RunPaths(
        out_json=Path(out).resolve(), split_json=Path(args.split_json).resolve(),
        ckpt_dir=Path(args.ckpt_dir).resolve(), cache_root=Path(args.cache_dir).resolve(),
        model_dir=Path(args.model_dir).resolve(), write_cache=False)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        s3.require_threads_2(args.threads)
        if args.lock_max_wait is not None and args.lock_max_wait < 0:
            raise ValueError("--lock-max-wait must be >= 0")
    except Exception as exc:
        print(f"[dual-preview] argument error: {exc}", flush=True)
        return 2

    smoke_only = bool(args.smoke_only)
    paths = _paths(args, smoke_only)
    guard = s3.EncoderSessionGuard()
    phase_evidence = []
    runtime = {"ort_version": None, "cpu": s3._cpu_name(), "encoder_memory_only": True}
    error = None
    exit_code = 0
    done = {}
    items = []
    expected_keys = []
    manifest = None
    try:
        manifest = load_frozen_split(paths.split_json)
        all_items = s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen")
        items = [select_smoke_item(all_items)] if smoke_only else all_items
        expected_keys = [str(item["key"]) for item in items]
        baseline_path = Path(args.baseline_json).resolve()
        baseline_rows_path = Path(args.baseline_rows_jsonl).resolve()
        baseline_by_key = load_baseline_rows(baseline_path, baseline_rows_path)
        baseline_sha256 = s3.sha256_file(baseline_path)
        if baseline_rows_path.exists():
            baseline_sha256 += ":" + s3.sha256_file(baseline_rows_path)
        signature = preview_checkpoint_signature(
            manifest=manifest, model_fingerprint=s3.model_fingerprint(paths.model_dir),
            baseline_sha256=baseline_sha256)
        if not smoke_only:
            smoke_path = Path(args.smoke_json).resolve()
            if not smoke_path.exists():
                raise RuntimeError(f"smoke gate artifact missing: {smoke_path}; run --smoke-only first")
            smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
            expected_smoke_key = str(select_smoke_item(all_items)["key"])
            if not validate_smoke_artifact(smoke, signature, expected_smoke_key):
                raise RuntimeError(
                    f"smoke gate is missing, stale, or bound to a different run: {smoke_path}")
        ckpt = s3.make_checkpoint(paths.ckpt_dir, signature)
        expected_ids = {f"dev_screen:{key}:{CONFIG_NAME}" for key in expected_keys}
        done = {key: value for key, value in ckpt.load_rows().items() if key in expected_ids}
        pending = [(s3.CONFIGS[CONFIG_NAME], item) for item in items
                   if f"dev_screen:{item['key']}:{CONFIG_NAME}" not in done]
        print(f"[dual-preview] resume {len(done)}/{len(items)}; pending={len(pending)}", flush=True)
        if pending:
            s3.check_paths_disk(paths)
            runtime["model_evidence"] = s3.model_file_evidence(paths.model_dir)
            enc_path = Path(s3.se.resolve_model_paths(paths.model_dir).encoder)
            run_args = SimpleNamespace(threads=s3.REQUIRED_THREADS,
                                       _pacing_by_config={CONFIG_NAME: True})
            paced_fn = functools.partial(evaluate_preview_item, baseline_by_key=baseline_by_key)
            with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                _, evidence = s3.run_baseline_q_phase(
                    paths=paths, q=8, pending=pending, ckpt=ckpt, done=done,
                    args=run_args, lock=lock, guard=guard, enc_path=enc_path,
                    make_encoder=e1a.LookaheadEncoder, paced_fn=paced_fn)
            runtime["ort_version"] = evidence["ort_version"]
            phase_evidence.append(evidence)
        else:
            phase_evidence.append({"phase": "baseline_q8", "skipped": "all requested rows checkpointed"})
        done = {key: value for key, value in ckpt.load_rows().items() if key in expected_ids}
    except KeyboardInterrupt:
        error = "KeyboardInterrupt"
        exit_code = 130
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        exit_code = 1

    rows = [done[f"dev_screen:{key}:{CONFIG_NAME}"] for key in expected_keys
            if f"dev_screen:{key}:{CONFIG_NAME}" in done]
    result = assemble_validation_result(
        rows, expected_keys=expected_keys, smoke_only=smoke_only, error=error,
        phase_evidence=phase_evidence, runtime=runtime, session_guard=guard.stats())
    result["run_signature"] = signature if "signature" in locals() else None
    result["smoke_key"] = expected_keys[0] if smoke_only and expected_keys else None
    result["script_sha256"] = s3.sha256_file(Path(__file__).resolve())
    result["written_paths"] = s3.paths_dict(paths)
    s3._write_json_atomic(paths.out_json, result)
    print(f"[dual-preview] verdict={result['verdict']} rows={len(rows)}/{len(expected_keys)} "
          f"RTF={result['compute_rtf']} preview_lag50={result['preview']['lag_stats']['p50']} "
          f"-> {paths.out_json}", flush=True)
    return exit_code if result["complete"] else (exit_code or 1)


if __name__ == "__main__":
    raise SystemExit(main())
