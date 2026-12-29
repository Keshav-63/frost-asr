#!/usr/bin/env python3
"""Test Q8/A6 + Exp 2C temp (L19-20, tau=1.25) combined with Q8-H14 on calib_dev & dev_screen."""
from __future__ import annotations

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
from experiments import frost_q8h14_confirm_dev_screen as hc  # noqa: E402
from experiments import frost_stage3_tier_a_probes as s3p  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


def main() -> int:
    model_dir = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
    enc_path = model_dir / "encoder.int8.onnx"
    manifest = dsp.load_frozen_split(Path(s3.DEFAULT_SPLIT_JSON).resolve())
    calib_dev = sorted(s3.load_pair_items(manifest["splits"]["calib_dev"], role="calib_dev"),
                       key=lambda x: str(x["key"]))
    dev_screen = sorted(s3.load_pair_items(manifest["splits"]["dev_screen"], role="dev_screen"),
                        key=lambda x: str(x["key"]))
    saved = json.loads((ROOT / "results" / "frost_q8a6_dual_state_preview.json").read_text(encoding="utf-8"))
    saved_by_k = {str(r["key"]): r for r in saved["rows"]}
    ds_base_ed = [int(saved_by_k[str(it["key"])]["oasr_wer"]["edits"]) for it in dev_screen]
    s2_raw = json.loads((ROOT / "results" / "frost_stage2_devl_p3z_dev_screen.raw_cache.json").read_text(encoding="utf-8"))
    h14_doc = json.loads((ROOT / "results" / "frost_q8h14_dev_screen.json").read_text(encoding="utf-8"))
    cd_base_ed = [int(r["edits"]) for r in h14_doc["calib_dev_arms"]["Q8A6_BASE"]["per_clip"]]
    wn = e1a.get_whisper_normalizer()

    tau = 1.25  # frozen from calib_dev sweep in frost_exp2c_temp_dev_screen.json
    feed_fn = lambda _ci: e2c.temperature_feeds(tau, enabled=True, lookahead_a=6)

    def _run_with_temp(enc, tdt_dec, raw_mel, ref, nq, na):
        orig_sess = enc.session
        orig_io = enc._io_enabled

        class _Proxy:
            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

            def run(self, out_names, feeds):
                f = dict(feeds)
                f.update(feed_fn(int(enc.n_chunks)))
                return self._real.run(out_names, f)

        enc.session = _Proxy(orig_sess)
        enc._io_enabled = False
        try:
            return hc._run_stream(enc, tdt_dec, raw_mel, ref, norm_q=nq, norm_a=na)
        finally:
            enc.session = orig_sess
            enc._io_enabled = orig_io

    out = {"tau": tau, "layers": [19, 20], "calib_dev_arms": {}, "dev_screen_arms": {}, "locked_eval_run": False}
    t0 = time.perf_counter()
    with s3.HeavyLock(verbose=True, max_wait_s=120.0):
        real_sess = s3p._build_exp2c_session(enc_path, kind="temp", threads=2)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)

        class _HideExp2c:
            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

            def get_inputs(self):
                return [i for i in self._real.get_inputs() if not i.name.startswith("exp2c_")]

        sess = _HideExp2c(real_sess)
        try:
            # 1) Q8/A6 + temp(1.25) (0 ms TTFT penalty)
            # 2) Q8H14(C0A16, N8/6) + temp(1.25)
            # 3) Q8H14(C0A16, N8/16) + temp(1.25)
            configs = [
                ("Q8A6_TEMP125", 6, 8, 6),
                ("Q8H14_C0A16_N8_6_TEMP125", 16, 8, 6),
                ("Q8H14_C0A16_N8_16_TEMP125", 16, 8, 16),
            ]
            for nm, c0a, nq, na in configs:
                enc = se.StatefulParakeetEncoder(
                    sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
                    mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=False,
                    conv_halo="mean",
                    chunk0_lookahead=(c0a if c0a != 6 else None),
                    chunk0_conv_halo=("mean" if c0a != 6 else None))
                cd_r = [_run_with_temp(enc, tdt_dec, it["raw_mel"], str(it["ref"]), nq, na) for it in calib_dev]
                ds_r = [_run_with_temp(enc, tdt_dec, it["raw_mel"], str(it["ref"]), nq, na) for it in dev_screen]
                out["calib_dev_arms"][nm] = hc._summarize(
                    nm, calib_dev, cd_r, base_edits=cd_base_ed, wn=wn,
                    config_info={"Q": 8, "A": 6, "chunk0_A": c0a, "norm": f"{nq}/{na}", "tau": tau})
                out["dev_screen_arms"][nm] = hc._summarize(
                    nm, dev_screen, ds_r, base_edits=ds_base_ed, wn=wn,
                    config_info={"Q": 8, "A": 6, "chunk0_A": c0a, "norm": f"{nq}/{na}", "tau": tau})
                # Compose + P3Z_STOCK (single_shot_utt)
                z_hyps = [s2_raw["p3b_utt_rep1"][str(it["key"])]["text"] if r["collapse_flagged"] else r["hypothesis"]
                          for it, r in zip(dev_screen, ds_r)]
                z_rows = [{**r, "hypothesis": h, "oasr_wer": ec.oasr_wer_per_utterance(str(it["ref"]), h)}
                          for it, r, h in zip(dev_screen, ds_r, z_hyps)]
                out["dev_screen_arms"][f"{nm}_PLUS_P3Z_STOCK"] = hc._summarize(
                    f"{nm}_PLUS_P3Z_STOCK", dev_screen, z_rows, base_edits=ds_base_ed, wn=wn,
                    config_info={"base": nm, "eos_verify": "z1_stock_single_shot_utt"})
                ca, da, za = out["calib_dev_arms"][nm], out["dev_screen_arms"][nm], out["dev_screen_arms"][f"{nm}_PLUS_P3Z_STOCK"]
                print(f"[combo] {nm:26s} | cd={ca['accuracy']['wer_percent']:6.3f}%({ca['accuracy']['edits']:2d}, Z1={ca['safety']['collapse_rows']}) "
                      f"| ds={da['accuracy']['wer_percent']:6.3f}%({da['accuracy']['edits']:2d}/640, Z1={da['safety']['collapse_rows']}, RTF={da['compute']['compute_rtf']:.4f}, reg={da['paired_vs_base']['regressed_clips']}) "
                      f"| +P3Z={za['accuracy']['wer_percent']:6.3f}%({za['accuracy']['edits']:2d}/640, reg={za['paired_vs_base']['regressed_clips']})", flush=True)
        finally:
            del tdt_dec, real_sess
            gc.collect()
    out["wall_s"] = round(time.perf_counter() - t0, 3)
    out_path = ROOT / "results" / "frost_q8h14_temp125_combo_dev_screen.json"
    s3._write_json_atomic(out_path, s3.to_jsonable(out))
    print(f"WROTE {out_path} ({out['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
