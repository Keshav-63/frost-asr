#!/usr/bin/env python3
"""Run one Exp 2C transform (tail4 or temp) in a fresh process (avoids 2-graph MemoryError)."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import exp2c_future_mass as e2c  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import frost_stage3_tier_a_probes as s3p  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("tail4", "temp"), required=True)
    ap.add_argument("--model-dir", default=str(s3.DEFAULT_MODEL_DIR))
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--saved-preview-json", default=str(s3p.DEFAULT_SAVED_PREVIEW))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--lock-max-wait", type=float, default=120.0)
    args = ap.parse_args(argv)

    manifest = dsp.load_frozen_split(Path(args.split_json).resolve())
    calib_dev = sorted(s3.load_pair_items(manifest["splits"]["calib_dev"], role="calib_dev"),
                       key=lambda x: str(x["key"]))
    dev_screen = sorted(s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen"),
                        key=lambda x: str(x["key"]))
    saved = json.loads(Path(args.saved_preview_json).read_text(encoding="utf-8"))
    saved_by_k = {str(r["key"]): r for r in saved["rows"]}
    ds_base_ed = [int(saved_by_k[str(it["key"])]["oasr_wer"]["edits"]) for it in dev_screen]
    ds_refs = [str(it["ref"]) for it in dev_screen]
    cd_refs = [str(it["ref"]) for it in calib_dev]
    aud_s = sum(float(it["raw_mel"].shape[1]) * 0.01 for it in dev_screen)
    wn = e1a.get_whisper_normalizer()
    enc_path = Path(se.resolve_model_paths(Path(args.model_dir).resolve()).encoder)
    grid = (0.5, 1.0, 2.0, 4.0) if args.kind == "tail4" else (1.1, 1.25, 1.5)

    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        real_sess = s3p._build_exp2c_session(enc_path, kind=args.kind, threads=2)
        tdt_dec = se.TDTDecoder(Path(args.model_dir).resolve(), threads=2)

        class _HideExp2cInputs:
            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

            def get_inputs(self):
                return [i for i in self._real.get_inputs() if not i.name.startswith("exp2c_")]

        sess = _HideExp2cInputs(real_sess)
        try:
            enc = se.StatefulParakeetEncoder(
                sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=False,
                conv_halo="mean")
            scores = {}
            best_v, best_w = None, 1e9
            for v in grid:
                fn = (lambda _ci, lv=v: e2c.tail4_feeds(lv, enabled=True, lookahead_a=6)) if args.kind == "tail4" \
                    else (lambda _ci, tv=v: e2c.temperature_feeds(tv, enabled=True, lookahead_a=6))
                rows = [s3p._run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]),
                                        norm_q=8, norm_a=6, extra_feed_fn=fn) for it in calib_dev]
                w = float(ec.oasr_wer(cd_refs, [r["hypothesis"] for r in rows])["pooled_wer_percent"])
                scores[str(v)] = round(w, 4)
                if w < best_w:
                    best_w, best_v = w, v
            best_fn = (lambda _ci, lv=best_v: e2c.tail4_feeds(lv, enabled=True, lookahead_a=6)) if args.kind == "tail4" \
                else (lambda _ci, tv=best_v: e2c.temperature_feeds(tv, enabled=True, lookahead_a=6))
            ds_rows = [s3p._run_stream(enc, tdt_dec, it["raw_mel"], str(it["ref"]),
                                       norm_q=8, norm_a=6, extra_feed_fn=best_fn) for it in dev_screen]
            arm = s3p._eval_arm(
                f"Q8A6_EXP2C_{args.kind.upper()}", dev_screen, ds_rows,
                base_edits=ds_base_ed, base_refs=ds_refs, wn=wn, total_audio_s=aud_s,
                config_info={"Q": 8, "A": 6, "halo": "mean", "exp2c": args.kind,
                             "selected": best_v, "calib_dev_scores": scores})
            out = {"kind": args.kind, "calib_dev_scores": scores, "selected": best_v, "arm": arm}
            s3._write_json_atomic(Path(args.out_json).resolve(), s3.to_jsonable(out))
            print(f"[exp2c-{args.kind}] calib_dev={scores} -> {best_v} | "
                  f"dev_screen OASR={arm['accuracy']['wer_percent']:.4f}% ({arm['accuracy']['edits']}/640) "
                  f"Z1={arm['safety']['collapse_rows']}", flush=True)
        finally:
            del tdt_dec, sess
            gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
