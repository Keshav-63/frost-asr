#!/usr/bin/env python3
"""Single-shot utterance-normalized offline anchor (DEVL P3B ceiling) on the 141 locked clips.

Strictly evaluation/reporting ONLY (one encoder session, memory-only graph, HeavyLock,
onnxruntime==1.22.0, threads=2). Measures exact official OASR WER, frost.wer/CER,
whisper_proxy, raw_hf, and exact single_shot_encode EOS latency/RTF on libri90,
long47, canaries, and tv.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1a_lookahead as e1a  # noqa: E402
from experiments import frost_locked_eval as fle  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402


def main() -> int:
    model_dir = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    wanted = ["libri90", "long47", "canaries", "tv"]
    items_by_key, ds_keys = fle._load_locked_datasets(Path(s3.DEFAULT_SPLIT_JSON).resolve(), wanted)
    uniq_keys: list[str] = []
    seen: set[str] = set()
    for ds in wanted:
        for k in ds_keys[ds]:
            if k not in seen:
                seen.add(k)
                uniq_keys.append(k)
    wn = e1a.get_whisper_normalizer()

    rows_by_k: dict[str, dict] = {}
    t0 = time.perf_counter()
    with s3.HeavyLock(verbose=True, max_wait_s=120.0):
        sess = se.build_encoder_session(
            enc_path, lookahead_q=8, threads=2, cache_dir=None,
            verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        try:
            for i, k in enumerate(uniq_keys, 1):
                it = items_by_key[k]
                raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
                rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
                ref = str(it.get("ref") or "")
                hyp = str(rs["text"])
                aud_s = float(raw.shape[1]) * 0.01
                rows_by_k[k] = {
                    "key": k, "set": it.get("set"), "idx": it.get("idx"),
                    "ref": ref, "hypothesis": hyp, "audio_s": round(aud_s, 4),
                    "refine_s": round(float(rs["refine_s"]), 6),
                    "empty": not bool(hyp.strip()),
                    "loop_4gram": bool(mtkv._count_loop_4gram(hyp)),
                    "oasr": ec.oasr_wer_per_utterance(ref, hyp) if ref.strip() else None,
                }
                if i % 25 == 0 or k == "tv":
                    print(f"[offline_utt] {i}/{len(uniq_keys)} {k:20s} ref_s={rs['refine_s']:.3f}s", flush=True)
        finally:
            del tdt_dec, sess
            gc.collect()

    summaries = {}
    for ds in wanted:
        rows = [rows_by_k[k] for k in ds_keys[ds]]
        refs = [r["ref"] for r in rows]
        hyps = [r["hypothesis"] for r in rows]
        oa = ec.oasr_wer(refs, hyps, crosscheck=True)
        w_ed = sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, hyps))
        w_n = sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, hyps))
        aud_s = sum(r["audio_s"] for r in rows)
        ref_arr = np.asarray([r["refine_s"] for r in rows], dtype=np.float64)
        summaries[ds] = {
            "n_clips": len(rows), "audio_s": round(aud_s, 3),
            "oasr_wer_percent": round(float(oa["pooled_wer_percent"]), 6),
            "edits": int(oa["edits"]), "S": int(oa["S"]), "D": int(oa["D"]), "I": int(oa["I"]), "N": int(oa["N"]),
            "whisper_proxy_wer_percent": round(100.0 * w_ed / w_n, 6) if w_n else None,
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, hyps)["pooled_wer_percent"]), 6),
            "eos_refine_s_total": round(float(ref_arr.sum()), 4),
            "eos_refine_rtf": round(float(ref_arr.sum()) / aud_s, 6) if aud_s else None,
            "eos_ms_p50": round(float(np.percentile(ref_arr, 50)) * 1000.0, 2),
            "eos_ms_p95": round(float(np.percentile(ref_arr, 95)) * 1000.0, 2),
            "eos_ms_max": round(float(ref_arr.max()) * 1000.0, 2),
            "empty": sum(1 for r in rows if r["empty"]),
            "loop_4gram": sum(1 for r in rows if r["loop_4gram"]),
        }

    peak_rss = round(float(getattr(psutil.Process().memory_info(), "peak_wset",
                                   psutil.Process().memory_info().rss)) / (1024.0 ** 2), 2)
    doc = {
        "schema": "frost.locked_offline_utt_anchor.v1",
        "evidence_label": "MEASURED",
        "ort_version": ort_ver, "threads": 2,
        "wall_s": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": peak_rss,
        "datasets": ds_keys,
        "summaries": summaries,
        "rows": list(rows_by_k.values()),
    }
    out_path = ROOT / "results" / "frost_locked_offline_utt_anchor.json"
    s3._write_json_atomic(out_path, s3.to_jsonable(doc))
    print(f"\n=== OFFLINE_UTT ANCHOR ({doc['wall_s']}s, peak_rss={peak_rss}MB) ===", flush=True)
    for ds, sm in summaries.items():
        print(f"  {ds:9s} n={sm['n_clips']:2d} | OASR={sm['oasr_wer_percent']:.4f}% ({sm['edits']}/{sm['N']}) "
              f"| wh={sm['whisper_proxy_wer_percent']:.4f}% | eos_rtf={sm['eos_refine_rtf']:.4f} "
              f"| eos_ms p50/p95/max={sm['eos_ms_p50']}/{sm['eos_ms_p95']}/{sm['eos_ms_max']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
