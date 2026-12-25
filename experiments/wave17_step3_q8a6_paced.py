#!/usr/bin/env python3
"""Wave-17 diagnostic: paced Q8/A6 dev_screen replay, reusing Step-3 machinery.

This is a separate diagnostic checkpoint/output. It does not alter the completed
Step-3 baseline, select a candidate, or open locked evaluation. The only encoder
graph is built in memory; every ORT phase runs under HeavyLock with two threads.
"""
from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from experiments import wave17_step3_small_e_baseline as s3
from frost.stream import stateful_encoder as se

ROOT = Path(__file__).resolve().parents[1]
TMP = s3.TMP
DEFAULT_OUT = ROOT / "results" / "wave17_step3_q8a6_paced.json"
DEFAULT_CKPT = TMP / "wave17" / "step3_q8a6_paced_ckpt"
CONFIG_NAME = "q8a6"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(DEFAULT_OUT))
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--split-seed", type=int, default=s3.DEFAULT_SPLIT_SEED)
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT))
    ap.add_argument("--cache-dir", default=str(s3.DEFAULT_CACHE_ROOT))
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--threads", type=int, default=s3.REQUIRED_THREADS)
    ap.add_argument("--lock-max-wait", type=float, default=None)
    return ap.parse_args(argv)


def _paths(args):
    return s3.RunPaths(
        out_json=Path(args.out_json).resolve(), split_json=Path(args.split_json).resolve(),
        ckpt_dir=Path(args.ckpt_dir).resolve(), cache_root=Path(args.cache_dir).resolve(),
        model_dir=Path(args.model_dir).resolve(), write_cache=False)


def _checkpoint_signature(manifest, model_dir):
    return s3.to_jsonable({
        "schema": "wave17.step3.q8a6_paced_diagnostic.v1", "phase": "baseline_q8",
        "model_fingerprint": s3.model_fingerprint(model_dir),
        "threads": s3.REQUIRED_THREADS, "graph_opts": list(s3.GRAPH_OPTS),
        "normalizer": s3.NORMALIZER_KIND, "L": s3.BASELINE_L, "W": s3.BASELINE_W,
        "rate": s3.RATE, "feed_ms": s3.FEED_MS, "config": CONFIG_NAME, "paced": True,
        "dev_screen_pairs": manifest["splits"]["dev_screen"],
        "split_digest": s3.split_digest(manifest),
        "scorer_contract": {"primary": s3.PRIMARY_SCORER, "raw_hf_secondary": True,
                            "legacy_whisper_proxy": True},
    })


def main(argv=None):
    args = parse_args(argv)
    try:
        s3.require_threads_2(args.threads)
        if args.lock_max_wait is not None and args.lock_max_wait < 0:
            raise ValueError("--lock-max-wait must be >= 0")
    except Exception as exc:
        print(f"[q8a6-paced] argument error: {exc}", flush=True)
        return 2

    paths = _paths(args)
    guard = s3.EncoderSessionGuard()
    phase_evidence = []
    error = None
    exit_code = 0
    runtime = {"ort_version": None, "cpu": s3._cpu_name(),
               "encoder_memory_only": True, "encoder_cache_dir": None}
    ckpt = None
    done = {}
    items = []
    manifest = None
    cfg = s3.CONFIGS[CONFIG_NAME]
    try:
        inputs = s3.collect_split_inputs(TMP)
        manifest = s3.build_or_load_split_manifest(paths.split_json, inputs, seed=args.split_seed)
        items = s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen")
        ckpt = s3.make_checkpoint(paths.ckpt_dir, _checkpoint_signature(manifest, paths.model_dir))
        expected_ids = {f"dev_screen:{it['key']}:{CONFIG_NAME}" for it in items}
        done = {k: v for k, v in ckpt.load_rows().items() if k in expected_ids}
        pending = [(cfg, it) for it in items if f"dev_screen:{it['key']}:{CONFIG_NAME}" not in done]
        print(f"[q8a6-paced] resume {len(done)}/{len(items)}; pending={len(pending)}", flush=True)
        if pending:
            s3.check_paths_disk(paths)
            model_evidence = s3.model_file_evidence(paths.model_dir)
            enc_path = Path(se.resolve_model_paths(paths.model_dir).encoder)
            run_args = SimpleNamespace(threads=s3.REQUIRED_THREADS,
                                       _pacing_by_config={CONFIG_NAME: True})
            with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
                rows, ev = s3.run_baseline_q_phase(
                    paths=paths, q=int(cfg.core_q), pending=pending, ckpt=ckpt, done=done,
                    args=run_args, lock=lock, guard=guard, enc_path=enc_path)
            runtime["ort_version"] = ev["ort_version"]
            runtime["model_evidence"] = model_evidence
            phase_evidence.append(ev)
        else:
            phase_evidence.append({"phase": "baseline_q8", "skipped": "all 30 rows checkpointed"})
        done = {k: v for k, v in ckpt.load_rows().items() if k in expected_ids}
    except KeyboardInterrupt:
        error = "KeyboardInterrupt"
        exit_code = 130
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        exit_code = 1

    rows = [done[f"dev_screen:{it['key']}:{CONFIG_NAME}"] for it in items
            if f"dev_screen:{it['key']}:{CONFIG_NAME}" in done]
    expected_keys = [str(it["key"]) for it in items]
    summary = s3.summarize_baseline_config(
        cfg, rows, paced=True, encoder_cache_dir="", expected_keys=expected_keys)
    summary.update({"encoder_cache_dir": None, "encoder_cache_path": None,
                    "encoder_memory_only": True, "encoder_cache_hit": True})
    complete = bool(summary["complete_30"] and error is None)
    result = s3.to_jsonable({
        "schema": "wave17.step3.q8a6_paced_diagnostic.v1",
        "experiment_id": "wave17_step3_q8a6_paced_diagnostic",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "measurement_label": "MEASURED" if complete else "PARTIAL",
        "complete": complete, "error": error, "diagnostic_only": True,
        "selection_allowed": False, "locked_eval_allowed": False, "locked_eval_run": False,
        "primary_scorer": s3.PRIMARY_SCORER,
        "scorer_implementation": s3.PRIMARY_SCORER_IMPLEMENTATION,
        "split": {"name": "dev_screen", "n_clips": len(items),
                  "manifest": str(paths.split_json),
                  "split_digest": s3.split_digest(manifest) if manifest else None},
        "summary": summary, "runtime": runtime, "phase_evidence": phase_evidence,
        "session_guard": guard.stats(), "written_paths": s3.paths_dict(paths),
        "notes": [
            "Separate paced diagnostic for the closest Step-3 accuracy point; not a selection run.",
            "Latency is paced model-clock lag, not gate-eligible independent acoustic lag.",
            "The encoder graph is built in memory; no encoder ONNX is serialized by this runner.",
            "No locked Libri90/canary/u24_paced22 evaluation was run.",
        ],
    })
    s3._write_json_atomic(paths.out_json, result)
    print(f"[q8a6-paced] complete={complete} rows={len(rows)} "
          f"OASR={summary.get('oasr_wer_percent')} RTF={summary.get('compute_rtf')} "
          f"lag50={summary.get('wall_lag_p50_s')} lag95={summary.get('wall_lag_p95_s')} "
          f"empty={summary.get('empty_count')} -> {paths.out_json}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
