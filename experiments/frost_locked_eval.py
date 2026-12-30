#!/usr/bin/env python3
"""Locked evaluation harness for approved Frost Q8/A6 Pareto winners.

Evaluates ONE arm per fresh process (single encoder session, memory-only graph,
HeavyLock, onnxruntime==1.22.0, threads=2) with JSONL checkpointing across:
  - libri90   : 90 clips (626.8 s, exact pairs from wave17_splits.json)
  - long47    : 47 clips (692.8 s, exact pairs from wave15/exp2e_h14_long47_ckpt/rows.jsonl)
  - canaries  : 12 clips (CANARY_12, exact resolved pairs; includes 1630 & 2702)
  - tv        : 1 clip   (43.4 s, testing_video_english_16k.wav; reference check noted)
  - paced22   : 22 clips (u24_paced22: CANARY_12 + first 10 Libri90, paced 1x stream clock)

Supports arms:
  - q8a6_base      : Q8/A6 mean-halo, N8/6 (paired baseline control)
  - q8h14_n8_6     : Q8/A6 mean-halo, chunk0_A=16 mean-halo, N8/6 (Winner 1)
  - q8h14_n8_16    : Q8/A6 mean-halo, chunk0_A=16 mean-halo, N8/16 (Winner 1 TTFT variant)
  - q8h14_c0a20    : Q8/A6 mean-halo, chunk0_A=20 mean-halo, N8/6 (Winner 1 alt)
  - q8a6_temp125   : Q8/A6 mean-halo + Exp 2C temp(tau=1.25, L19-20), N8/6, IOBinding (Winner 2)

For every clip, measures:
  - main streaming transcript + official OASR (fc2f8dd5a42b), frost.wer/CER, whisper_proxy, raw_hf
  - collapse flags (Z1 stock + Z1 mincore4 + empty + loop_4gram)
  - P3Z_STOCK inline single-shot utterance-norm EOS refinement on Z1-flagged clips ONLY
    (for temp125, temperature bypass is disabled during EOS verify so it runs stock encoder!)
  - optional paced22 1x dual-state preview metrics (model_clock, gate_eligible=false)
  - paired bootstrap delta vs q8a6_base (if baseline JSON passed) and historical U24/H14-U24 anchors
"""
from __future__ import annotations

import argparse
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
from experiments import exp2c_future_mass as e2c  # noqa: E402
from experiments import exp2e_negative_control as e2e  # noqa: E402
from experiments import frost_q8a6_dual_state_preview as dsp  # noqa: E402
from experiments import frost_stage2_devl_and_p3z as s2  # noqa: E402
from experiments import frost_stage3_tier_a_probes as s3p  # noqa: E402
from experiments import frost_step2_fast_checks as s2fc  # noqa: E402
from experiments import mtkv_proto as mtkv  # noqa: E402
from experiments import paced_token_latency as paced  # noqa: E402
from experiments import wave17_eval_contract as ec  # noqa: E402
from experiments import wave17_step3_small_e_baseline as s3  # noqa: E402
from frost import wer as fwer  # noqa: E402
from frost.stream import lookahead_preview as lp  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402

TMP = s3.TMP
WAVE15 = TMP / "wave15"

ARMS = {
    "q8a6_base":    dict(chunk0_a=6,  norm_q=8, norm_a=6,  tau=None),
    "q8h8_n8_16":   dict(chunk0_a=8,  norm_q=8, norm_a=16, tau=None),
    "q8h14_n8_6":   dict(chunk0_a=16, norm_q=8, norm_a=6,  tau=None),
    "q8h14_n8_16":  dict(chunk0_a=16, norm_q=8, norm_a=16, tau=None),
    "q8h14_c0a20":  dict(chunk0_a=20, norm_q=8, norm_a=6,  tau=None),
    "q8a6_temp125": dict(chunk0_a=6,  norm_q=8, norm_a=6,  tau=1.25),
}

CANARY_PAIRS = [
    ("known:1008", "test-clean", 1008),
    ("known:1533", "test-clean", 1533),
    ("known:1701", "test-clean", 1701),
    ("known:567",  "test-clean", 567),
    ("known:1029", "test-clean", 1029),
    ("known:1455", "test-clean", 1455),
    ("known:1790", "test-clean", 1790),
    ("known:258",  "test-clean", 258),
    ("test-clean_long:319", "test-clean", 319),
    ("test-other_long:354", "test-other", 354),
    ("test-other:2702",     "test-other", 2702),
    ("test-clean:1630",     "test-clean", 1630),
]


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_pair_map(pairs: list[tuple[str, str, int]]) -> dict[str, dict]:
    by_split: dict[str, list[int]] = {}
    for _k, sp, idx in pairs:
        by_split.setdefault(sp, []).append(int(idx))
    rows_by_split = {sp: e1a._parquet_rows(sp, sorted(set(idxs))) for sp, idxs in by_split.items()}
    out = {}
    for k, sp, idx in pairs:
        row = rows_by_split[sp][int(idx)]
        audio = np.asarray(row["audio"], dtype=np.float32)
        raw = np.ascontiguousarray(e1a._raw_logmel(audio), dtype=np.float32)
        out[k] = {
            "key": k, "set": sp, "idx": int(idx), "role": "locked_eval",
            "group": "clean" if sp == "test-clean" else "other",
            "ref": str(row["text"]),
            "dur_s": round(float(len(audio)) / 16000.0, 4),
            "source_dur_s": round(float(len(audio)) / 16000.0, 4),
            "raw_mel": raw,
        }
    return out


def _load_locked_datasets(split_json: Path, wanted: list[str]) -> tuple[dict[str, dict], dict[str, list[str]]]:
    manifest = json.loads(split_json.read_text(encoding="utf-8"))
    le = manifest["locked_eval"]

    # Build master pair specs
    libri90_pairs = [(f"{sp}:{idx}", sp, int(idx)) for sp, idx in le["libri90"]["pairs"]]
    l47_rows = _load_jsonl(WAVE15 / "exp2e_h14_long47_ckpt" / "rows.jsonl")
    long47_pairs = [(str(r["key"]), str(r["set"]), int(r["idx"])) for r in l47_rows]

    all_pairs: list[tuple[str, str, int]] = []
    ds_keys: dict[str, list[str]] = {}
    need_set = set(wanted)
    if "libri90" in need_set or "paced22" in need_set:
        all_pairs.extend(libri90_pairs)
    if "libri90" in need_set:
        ds_keys["libri90"] = [p[0] for p in libri90_pairs]
    if "long47" in need_set:
        all_pairs.extend(long47_pairs)
        ds_keys["long47"] = [p[0] for p in long47_pairs]
    if "canaries" in need_set or "paced22" in need_set:
        all_pairs.extend(CANARY_PAIRS)
    if "canaries" in need_set:
        ds_keys["canaries"] = [p[0] for p in CANARY_PAIRS]
    if "paced22" in need_set:
        ds_keys["paced22"] = [p[0] for p in CANARY_PAIRS] + [p[0] for p in libri90_pairs[:10]]

    # Deduplicate pair loads by (split, idx) to save RAM & mel time
    uniq_by_si: dict[tuple[str, int], str] = {}
    uniq_pairs: list[tuple[str, str, int]] = []
    for k, sp, idx in all_pairs:
        si = (sp, idx)
        if si not in uniq_by_si:
            uniq_by_si[si] = k
            uniq_pairs.append((k, sp, idx))
    si_items = _load_pair_map(uniq_pairs)
    by_si = {(it["set"], it["idx"]): it for it in si_items.values()}
    items_by_key: dict[str, dict] = {}
    for k, sp, idx in all_pairs:
        if k not in items_by_key:
            src = by_si[(sp, idx)]
            items_by_key[k] = {**src, "key": k}

    if "tv" in need_set:
        tv_item = e1a.load_dataset_items(ROOT, TMP, "tv")[0]
        tv_item["key"] = "tv"
        tv_item["ref"] = str(tv_item.get("ref") or "")
        items_by_key["tv"] = tv_item
        ds_keys["tv"] = ["tv"]

    return items_by_key, ds_keys


def _score_subset(rows: list[dict], wn, *, has_ref: bool = True) -> dict:
    aud_s = sum(float(r["audio_s"]) for r in rows)
    enc_s = sum(float(r["enc_s"]) for r in rows)
    dec_s = sum(float(r["dec_s"]) for r in rows)
    pdec_s = sum(float(r.get("preview_decode_s") or 0.0) for r in rows)
    ref_s = sum(float(r.get("refine_s") or 0.0) for r in rows)
    comp_main = enc_s + dec_s + pdec_s
    comp_p3z = comp_main + ref_s

    res = {
        "n_clips": len(rows),
        "audio_s": round(aud_s, 3),
        "compute": {
            "enc_s": round(enc_s, 4), "dec_s": round(dec_s, 4),
            "preview_decode_s": round(pdec_s, 4), "refine_s": round(ref_s, 4),
            "compute_rtf_main": round(comp_main / aud_s, 6) if aud_s else None,
            "compute_rtf_p3z": round(comp_p3z / aud_s, 6) if aud_s else None,
        },
        "safety": {
            "z1_stock": sum(1 for r in rows if r["z1_stock"]),
            "z1_mincore4": sum(1 for r in rows if r["z1_mincore4"]),
            "empty": sum(1 for r in rows if r["empty"]),
            "loop_4gram": sum(1 for r in rows if r["loop_4gram"]),
            "p3z_triggered": sum(1 for r in rows if r["z1_stock"]),
            "p3z_post_empty": sum(1 for r in rows if not (r["final_hyp_with_p3z"] or "").strip()),
            "p3z_post_loop_4gram": sum(1 for r in rows if bool(mtkv._count_loop_4gram(r["final_hyp_with_p3z"]))),
            "non_flagged_bit_exact": all(
                r["final_hyp_with_p3z"] == r["hypothesis"] for r in rows if not r["z1_stock"]
            ),
        },
    }
    if has_ref and all(str(r.get("ref") or "").strip() for r in rows):
        refs = [str(r["ref"]) for r in rows]
        hyps = [str(r["hypothesis"]) for r in rows]
        p3z_hyps = [str(r["final_hyp_with_p3z"]) for r in rows]
        oa_m = ec.oasr_wer(refs, hyps, crosscheck=True)
        oa_p = ec.oasr_wer(refs, p3z_hyps, crosscheck=True)
        wm_ed = sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, hyps))
        wm_n = sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, hyps))
        wp_ed = sum(int(e1a.wer_counts(r, h, wn)["edits"]) for r, h in zip(refs, p3z_hyps))
        wp_n = sum(int(e1a.wer_counts(r, h, wn)["words"]) for r, h in zip(refs, p3z_hyps))
        res["main"] = {
            "oasr_wer_percent": round(float(oa_m["pooled_wer_percent"]), 6),
            "edits": int(oa_m["edits"]), "S": int(oa_m["S"]), "D": int(oa_m["D"]), "I": int(oa_m["I"]),
            "N": int(oa_m["N"]),
            "macro_utt_wer_percent": round(float(oa_m["macro_utt_wer_percent"]), 6),
            "whisper_proxy_wer_percent": round(100.0 * wm_ed / wm_n, 6) if wm_n else None,
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, hyps)["pooled_wer_percent"]), 6),
        }
        res["plus_p3z_stock"] = {
            "oasr_wer_percent": round(float(oa_p["pooled_wer_percent"]), 6),
            "edits": int(oa_p["edits"]), "S": int(oa_p["S"]), "D": int(oa_p["D"]), "I": int(oa_p["I"]),
            "N": int(oa_p["N"]),
            "macro_utt_wer_percent": round(float(oa_p["macro_utt_wer_percent"]), 6),
            "whisper_proxy_wer_percent": round(100.0 * wp_ed / wp_n, 6) if wp_n else None,
            "frost_wer_percent": round(100.0 * float(fwer.corpus_wer(refs, p3z_hyps)), 6),
            "frost_cer_percent": round(100.0 * float(fwer.corpus_cer(refs, p3z_hyps)), 6),
            "raw_hf_wer_percent": round(float(ec.hf_wer(refs, p3z_hyps)["pooled_wer_percent"]), 6),
        }
    return res


def _run_unpaced_clip(enc, tdt_dec, sess, item: dict, cfg_spec: dict) -> dict:
    raw = np.ascontiguousarray(np.asarray(item["raw_mel"], dtype=np.float32))
    enc.reset()
    tdt = se.IncrementalTDT(tdt_dec, collect_join_stats=False)
    norm = se.RunningNormalizer()
    norm.set_encoder_geometry(int(cfg_spec["norm_q"]), int(cfg_spec["norm_a"]))
    enc_s = dec_s = 0.0
    chunks_all = []
    chunk_meta = []

    def _consume(chs):
        nonlocal dec_s
        for ch in chs:
            t0 = time.perf_counter()
            ch.tokens = tdt.feed(ch.frames)
            dec_s += time.perf_counter() - t0
            lo = int(ch.pos_core)
            hi = min(int(raw.shape[1]), lo + se.SUBSAMPLE * int(ch.core))
            ch.raw_mel_max = float(np.max(raw[:, lo:hi])) if hi > lo else None
            chunks_all.append(ch)
            chunk_meta.append({
                "chunk": int(ch.chunk), "core": int(ch.core), "T_new": int(ch.T_new),
                "n_tokens": len(ch.tokens), "speech_active": bool(getattr(ch, "speech_active", True)),
            })

    for pos in range(0, int(raw.shape[1]), 10):
        nrm = norm.update(raw[:, pos:pos + 10])
        if nrm.shape[1]:
            t0 = time.perf_counter()
            chs = enc.feed_mel(nrm)
            enc_s += time.perf_counter() - t0
            _consume(chs)
    tail = norm.flush()
    if tail.shape[1]:
        t0 = time.perf_counter()
        chs = enc.feed_mel(tail)
        enc_s += time.perf_counter() - t0
        _consume(chs)
    t0 = time.perf_counter()
    chs = enc.finish()
    enc_s += time.perf_counter() - t0
    _consume(chs)

    text = tdt.text
    col = e2e._collapse_fields(chunks_all, text)
    z1_stock = bool(col["collapse_flagged"])
    z1_mc4, _ = s2._z1_confirmed_mincore(chunk_meta, min_core=4)
    ref_s = 0.0
    final_hyp = text
    if z1_stock:
        u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
        if cfg_spec["tau"] is not None:
            old_extra = sess._extra
            sess._extra = {
                k2: np.ascontiguousarray(v2)
                for k2, v2 in e2c.temperature_feeds(1.0, enabled=False, lookahead_a=6).items()
            }
            try:
                rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
            finally:
                sess._extra = old_extra
        else:
            rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
        ref_s = float(rs["refine_s"])
        final_hyp = rs["text"]

    ref = str(item.get("ref") or "")
    aud_s = float(raw.shape[1]) * 0.01
    row = {
        "key": str(item["key"]), "set": item.get("set"), "idx": item.get("idx"),
        "ref": ref, "audio_s": round(aud_s, 4),
        "hypothesis": text, "final_hyp_with_p3z": final_hyp,
        "z1_stock": z1_stock, "z1_mincore4": bool(z1_mc4),
        "empty": bool(col["empty"]), "loop_4gram": bool(col["loop_4gram"]),
        "collapse_reasons": list(col["collapse_reasons"]),
        "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
        "preview_decode_s": 0.0, "refine_s": round(ref_s, 6),
        "n_chunks": len(chunks_all),
        "n_tokens": len(tdt.trace),
    }
    if ref.strip():
        row["oasr_main"] = ec.oasr_wer_per_utterance(ref, text)
        row["oasr_p3z"] = ec.oasr_wer_per_utterance(ref, final_hyp)
    return row


def _pct(vals: list[float], q: float):
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 5) if vals else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=tuple(ARMS.keys()), required=True)
    ap.add_argument("--datasets", default="libri90,long47,canaries,tv,paced22")
    ap.add_argument("--model-dir", default=r"C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2")
    ap.add_argument("--split-json", default=str(s3.DEFAULT_SPLIT_JSON))
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--lock-max-wait", type=float, default=120.0)
    args = ap.parse_args(argv)

    ort_ver = s3._installed_ort_version()
    if ort_ver != s3.REQUIRED_ORT_VERSION:
        raise RuntimeError(f"Expected onnxruntime=={s3.REQUIRED_ORT_VERSION}, got {ort_ver}")

    spec = ARMS[args.arm]
    wanted = [x.strip() for x in args.datasets.split(",") if x.strip()]
    out_path = Path(args.out_json).resolve() if args.out_json else (ROOT / "results" / f"frost_locked_{args.arm}.json")
    model_dir = Path(args.model_dir).resolve()
    enc_path = Path(se.resolve_model_paths(model_dir).encoder)
    wn = e1a.get_whisper_normalizer()

    print(f"[locked:{args.arm}] loading datasets={wanted}...", flush=True)
    items_by_key, ds_keys = _load_locked_datasets(Path(args.split_json).resolve(), wanted)
    # Deduplicate unpaced keys across libri90, long47, canaries, tv
    unpaced_keys: list[str] = []
    seen_uk: set[str] = set()
    for ds in ("libri90", "long47", "canaries", "tv"):
        for k in ds_keys.get(ds, []):
            if k not in seen_uk:
                seen_uk.add(k)
                unpaced_keys.append(k)
    print(f"[locked:{args.arm}] unique unpaced clips={len(unpaced_keys)} | paced22={len(ds_keys.get('paced22', []))}", flush=True)

    unpaced_rows: dict[str, dict] = {}
    paced_rows: list[dict] = []
    first_prev_w: list[float] = []
    first_comm_w: list[float] = []
    prev_all_l: list[float] = []
    prev_steady_l: list[float] = []
    stab_all_l: list[float] = []
    stab_steady_l: list[float] = []
    t0_all = time.perf_counter()

    with s3.HeavyLock(verbose=True, max_wait_s=args.lock_max_wait):
        if spec["tau"] is None:
            sess = se.build_encoder_session(
                enc_path, lookahead_q=8, threads=2, cache_dir=None,
                verbose=False, check=True, graph_opts=s3.GRAPH_OPTS)
            real_sess = sess
        else:
            real_sess = s3p._build_exp2c_session(enc_path, kind="temp", threads=2)
            extra = e2c.temperature_feeds(spec["tau"], enabled=True, lookahead_a=6)
            sess = s2fc._HideExp2cIOProxy(real_sess, extra)
        tdt_dec = se.TDTDecoder(model_dir, threads=2)
        enc = e1a.LookaheadEncoder(
            sess, core_q=8, lookahead=6, left_cache=128, cache_window=128,
            mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True,
            conv_halo="mean",
            chunk0_lookahead=(spec["chunk0_a"] if spec["chunk0_a"] != 6 else None),
            chunk0_conv_halo=("mean" if spec["chunk0_a"] != 6 else None))
        if spec["tau"] is not None:
            enc._io_enabled = True  # proxy wraps real ort.InferenceSession and binds exp2c_* scalars
        try:
            # 1) Unpaced unique Libri + TV clips
            for idx_k, k in enumerate(unpaced_keys, 1):
                it = items_by_key[k]
                row = _run_unpaced_clip(enc, tdt_dec, sess, it, spec)
                unpaced_rows[k] = row
                if idx_k % 20 == 0 or row["z1_stock"] or k in ("tv", "known:1455", "known:1790", "test-other:2702", "test-clean:1630"):
                    ed = row["oasr_main"]["edits"] if "oasr_main" in row else "-"
                    ep = row["oasr_p3z"]["edits"] if "oasr_p3z" in row else "-"
                    print(f"[{args.arm}] {idx_k}/{len(unpaced_keys)} {k:22s} dur={row['audio_s']:5.1f}s "
                          f"ed={ed} p3z={ep} z1={row['z1_stock']} emp={row['empty']} loop={row['loop_4gram']}",
                          flush=True)

            # 2) Paced 1x dual-state preview on paced22 (if requested)
            if "paced22" in ds_keys:
                cfg = s3.GeometryConfig(
                    name=args.arm, role="locked_eval", core_q=8, lookahead=6,
                    halo="mean", description=f"Locked eval paced22 {args.arm}")
                for idx_p, k in enumerate(ds_keys["paced22"], 1):
                    it = items_by_key[k]
                    raw = np.ascontiguousarray(np.asarray(it["raw_mel"], dtype=np.float32))
                    ad = s2fc._AlignedDualStateAdapter(
                        enc, tdt_dec, cfg, raw, segment_id=k,
                        norm_q=spec["norm_q"], norm_a=spec["norm_a"], chunk0_a=spec["chunk0_a"])
                    trow = paced.run_paced_utterance(
                        ad, raw, key=k, dataset="paced22", config=args.arm,
                        rate=1.0, feed_ms=100.0, clock=paced.MonotonicClock(),
                        measurement_label="MEASURED",
                        source_dur_s=float(it.get("dur_s") or 0.0),
                        row_id=f"paced22:{k}:{args.arm}")
                    ad.restore()
                    text = trow["committed_text"]
                    col = e2e._collapse_fields(ad.chunks, text)
                    z1_stock = bool(col["collapse_flagged"])
                    # Reuse unpaced refinement time/text if already computed on same key
                    if k in unpaced_rows and unpaced_rows[k]["hypothesis"] == text:
                        ref_s = float(unpaced_rows[k]["refine_s"])
                        final_hyp = str(unpaced_rows[k]["final_hyp_with_p3z"])
                        exact_u = True
                    else:
                        exact_u = (k not in unpaced_rows)
                        ref_s = 0.0
                        final_hyp = text
                        if z1_stock:
                            u_mel = np.ascontiguousarray(se.normalize_utterance_raw(raw), dtype=np.float32)
                            if spec["tau"] is not None:
                                old_extra = sess._extra
                                sess._extra = {
                                    k2: np.ascontiguousarray(v2)
                                    for k2, v2 in e2c.temperature_feeds(1.0, enabled=False, lookahead_a=6).items()
                                }
                                try:
                                    rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
                                finally:
                                    sess._extra = old_extra
                            else:
                                rs = s2._single_shot_timed(sess, tdt_dec, u_mel)
                            ref_s = float(rs["refine_s"])
                            final_hyp = rs["text"]
                    enc_s, dec_s = s3.chunk_work_seconds(trow["chunks"])
                    p_evs = list(ad.preview_events)
                    c_evs = list(ad.committed_events)
                    fp = [float(e["event_wall_s"]) for e in p_evs if e["text"]]
                    fc = [float(e["event_wall_s"]) for e in c_evs if e["tokens"]]
                    if fp:
                        first_prev_w.append(min(fp))
                    if fc:
                        first_comm_w.append(min(fc))
                    for e in p_evs:
                        for tk in e.get("tokens", []):
                            lg = float(tk["lag_s"])
                            prev_all_l.append(lg)
                            if int(e["revision"]) >= 1:
                                prev_steady_l.append(lg)
                    for e in c_evs:
                        for tk in e.get("tokens", []):
                            lg = float(tk["lag_s"])
                            stab_all_l.append(lg)
                            if int(e["revision"]) >= 1:
                                stab_steady_l.append(lg)
                    paced_rows.append({
                        "key": k, "ref": str(it["ref"]), "audio_s": round(float(raw.shape[1]) * 0.01, 4),
                        "hypothesis": text, "final_hyp_with_p3z": final_hyp,
                        "exact_vs_unpaced": exact_u,
                        "z1_stock": z1_stock, "z1_mincore4": False,
                        "empty": bool(col["empty"]), "loop_4gram": bool(col["loop_4gram"]),
                        "enc_s": round(enc_s, 6), "dec_s": round(dec_s, 6),
                        "preview_decode_s": round(float(ad.preview_decode_s), 6),
                        "refine_s": round(ref_s, 6),
                        "first_preview_s": min(fp) if fp else None,
                        "first_commit_s": min(fc) if fc else None,
                        "late_feed_count": int(trow["late_feed_count"]),
                        "preview_survival": lp.preview_survival(p_evs, ad.tdt.trace),
                        "preview_events": p_evs,
                    })
                    if idx_p % 6 == 0 or z1_stock:
                        print(f"[{args.arm}:p22] {idx_p}/22 {k:22s} z1={z1_stock} fp={min(fp) if fp else -1:.3f}s", flush=True)
        finally:
            del enc, tdt_dec, sess, real_sess
            gc.collect()

    summaries = {}
    for ds in ("libri90", "long47", "canaries"):
        if ds in ds_keys:
            summaries[ds] = _score_subset([unpaced_rows[k] for k in ds_keys[ds]], wn, has_ref=True)
    if "tv" in ds_keys:
        tv_r = unpaced_rows["tv"]
        summaries["tv"] = _score_subset([tv_r], wn, has_ref=bool(tv_r["ref"].strip()))
        summaries["tv"]["hypothesis"] = tv_r["hypothesis"]
        summaries["tv"]["final_hyp_with_p3z"] = tv_r["final_hyp_with_p3z"]
        summaries["tv"]["n_words_hyp"] = len(tv_r["hypothesis"].split())
    if "paced22" in ds_keys:
        p22_s = _score_subset(paced_rows, wn, has_ref=True)
        p22_s["latency_model_clock"] = {
            "alignment_clock": "model_clock", "gate_eligible": False,
            "first_preview_p50_s": _pct(first_prev_w, 50),
            "first_preview_p95_s": _pct(first_prev_w, 95),
            "first_commit_p50_s": _pct(first_comm_w, 50),
            "first_commit_p95_s": _pct(first_comm_w, 95),
            "preview_lag_all_p50_s": _pct(prev_all_l, 50),
            "preview_lag_all_p95_s": _pct(prev_all_l, 95),
            "preview_lag_steady_p50_s": _pct(prev_steady_l, 50),
            "preview_lag_steady_p95_s": _pct(prev_steady_l, 95),
            "stable_lag_all_p50_s": _pct(stab_all_l, 50),
            "stable_lag_all_p95_s": _pct(stab_all_l, 95),
            "stable_lag_steady_p50_s": _pct(stab_steady_l, 50),
            "stable_lag_steady_p95_s": _pct(stab_steady_l, 95),
        }
        p22_s["preview"] = {
            "survival": dsp._survival_pool(paced_rows),
            "visible_revisions": dsp.visible_revision_metrics(paced_rows),
        }
        p22_s["exact_vs_unpaced"] = f"{sum(1 for r in paced_rows if r['exact_vs_unpaced'])}/{len(paced_rows)}"
        summaries["paced22"] = p22_s

    peak_rss = round(float(getattr(psutil.Process().memory_info(), "peak_wset",
                                   psutil.Process().memory_info().rss)) / (1024.0 ** 2), 2)
    doc = {
        "schema": "frost.locked_eval.v1",
        "evidence_label": "MEASURED",
        "arm": args.arm,
        "config": spec,
        "ort_version": ort_ver,
        "threads": 2,
        "wall_s": round(time.perf_counter() - t0_all, 3),
        "peak_rss_mb": peak_rss,
        "datasets": ds_keys,
        "summaries": summaries,
        "unpaced_rows": list(unpaced_rows.values()),
        "paced22_rows": [{k: v for k, v in r.items() if k != "preview_events"} for r in paced_rows],
    }
    s3._write_json_atomic(out_path, s3.to_jsonable(doc))
    print(f"\n=== LOCKED EVAL SUMMARY: {args.arm} ({doc['wall_s']}s, peak_rss={peak_rss}MB) ===", flush=True)
    for ds in ("libri90", "long47", "canaries", "tv", "paced22"):
        if ds not in summaries:
            continue
        sm = summaries[ds]
        m = sm.get("main") or {}
        p = sm.get("plus_p3z_stock") or {}
        sf = sm["safety"]
        cp = sm["compute"]
        print(f"  {ds:9s} n={sm['n_clips']:2d} | main={m.get('oasr_wer_percent', 'n/a')}% ({m.get('edits')}/{m.get('N')}) "
              f"| +P3Z={p.get('oasr_wer_percent', 'n/a')}% ({p.get('edits')}/{p.get('N')}) "
              f"| RTF={cp['compute_rtf_main']}/{cp['compute_rtf_p3z']} "
              f"| Z1={sf['z1_stock']} emp={sf['empty']} loop={sf['loop_4gram']}", flush=True)
        if ds == "paced22":
            lm = sm["latency_model_clock"]
            print(f"            fp={lm['first_preview_p50_s']}/{lm['first_preview_p95_s']}s | "
                  f"prev_steady={lm['preview_lag_steady_p50_s']}/{lm['preview_lag_steady_p95_s']}s | "
                  f"stable_steady={lm['stable_lag_steady_p50_s']}/{lm['stable_lag_steady_p95_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
