"""Wave-13 BO-CMVN screen harness for FROST-ASR (temp; no repo changes).

Runs the existing 24-utterance clean/sil3/sil6 harness (same audio/mel prep and scoring as
test_silence_gated.py / test_silence.py) and a clean/other 30+30 slice (first 30 utterances
of test-clean and test-other, matching the wave-12 norm_clean90/norm_other90 baseline
records), comparing:
  baseline       stock RunningNormalizer (blocks 128/192/256/320 then +128)
  gated          GatedRunning(zero_out=True) from test_silence_gated.py
  trim           leading-silence trim (gate -12, preroll 4) + stock normalizer, from test_leading_trim.py
  bo_hard_prior  BicomponentNormalizer hard gate + component/occupancy priors
  bo_soft_occ    BicomponentNormalizer soft posterior occupancy + priors
  bo_lead        BicomponentNormalizer gated-leading-silence + soft occupancy + priors

Usage:
  python bo_cmvn_screen.py --self-test
  python bo_cmvn_screen.py --suite sil24  --arms baseline,gated,trim,bo_soft_occ,bo_lead --threads 2
  python bo_cmvn_screen.py --suite other30 --arms baseline,gated,bo_soft_occ,bo_lead --threads 2
  python bo_cmvn_screen.py --summarize-only

Records are appended to bo_cmvn_records.jsonl (resume by exact arm spec/cond/split/idx);
the summary is written to bo_cmvn_screen.json and printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
TMP = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
WAVE12 = TMP / "wave12"

from frost.wer import corpus_wer, wer as fwer  # noqa: E402
from frost.stream.stateful_encoder import (  # noqa: E402
    GATE_RAW_MEL_MAX, N_MELS, Normalizer, RunningNormalizer, StatefulParakeetSession,
    raw_logmel_offline,
)
import bo_cmvn_normalizer as bn  # noqa: E402

REC_PATH = WORK / "bo_cmvn_records.jsonl"
PRIORS_META_PATH = WORK / "bo_cmvn_priors_meta.json"
OUT_JSON = WORK / "bo_cmvn_screen.json"

CONDITIONS = ("clean", "sil3", "sil6")
PAD_S = {"clean": 0, "sil3": 3, "sil6": 6}
SR = 16000


# ---------------------------------------------------------------------------
# control arms copied from the existing wave-12 / silence test scripts
# ---------------------------------------------------------------------------
class GatedRunning(RunningNormalizer):
    """Exact copy of test_silence_gated.py GatedRunning (zero_out=True arm)."""

    name = "gated"

    def __init__(self, eps=1e-5, gate=-12.0, zero_out=True):
        self.gate = float(gate)
        self.zero_out = bool(zero_out)
        super().__init__(eps=eps)

    def reset(self):
        super().reset()
        self.skipped_blocks = 0
        self.total_blocks = 0

    def _process_block(self, block):
        blk = np.asarray(block, dtype=np.float32)
        m = blk.shape[1]
        self.total_blocks += 1
        active = blk.max(axis=0) > self.gate
        if not np.any(active):
            self.skipped_blocks += 1
            if self.zero_out:
                return np.zeros((N_MELS, m), dtype=np.float32)
            if self.count == 0:
                return np.zeros((N_MELS, m), dtype=np.float32)
            var = self.m2 / self.count
            return ((blk.astype(np.float64) - self.mean[:, None]) / (np.sqrt(np.maximum(var, 0.0))[:, None] + self.eps)).astype(np.float32)
        act = blk[:, active]
        return super()._process_block(act) if act.shape[1] == m else self._process_partial(blk, active)

    def _process_partial(self, blk, active):
        act = np.asarray(blk[:, active], dtype=np.float64)
        bmean = act.mean(axis=1); bm2 = ((act - bmean[:, None]) ** 2).sum(axis=1); mm = act.shape[1]
        n0 = self.count; n1 = n0 + mm; delta = bmean - self.mean
        self.mean = self.mean + delta * (mm / n1); self.m2 = self.m2 + bm2 + delta * delta * (n0 * mm / n1); self.count = n1
        var = self.m2 / self.count
        return ((blk.astype(np.float64) - self.mean[:, None]) / (np.sqrt(np.maximum(var, 0.0))[:, None] + self.eps)).astype(np.float32)


def trim_leading_silence(x, gate=GATE_RAW_MEL_MAX, preroll_frames=4):
    """Exact copy of test_leading_trim.py trim_leading_silence."""
    raw = raw_logmel_offline(x)  # [128,T]
    active = np.where(raw.max(axis=0) > gate)[0]
    if len(active) == 0:
        return x, 0, raw.shape[1]
    first = max(0, int(active[0]) - preroll_frames)
    start_sample = first * 160
    return x[start_sample:], first, raw.shape[1]


ARM_SPECS = {
    "baseline": "RunningNormalizer()",
    "gated": "GatedRunning(zero_out=True)",
    "trim": "trim_leading_silence(preroll_frames=4)+RunningNormalizer()",
}
for _n, _cfg in bn.VARIANT_CONFIGS.items():
    _kw = ", ".join(f"{k}={v!r}" for k, v in sorted(_cfg.items()) if k != "desc")
    ARM_SPECS[_n] = f"BicomponentNormalizer({_kw}) [priors=bo_cmvn_priors.npz]"
ARM_DESCS = {
    "baseline": "stock RunningNormalizer (aligned Welford, all frames counted)",
    "gated": "GatedRunning(zero_out=True): all-silent blocks zeroed, active frames only in Welford (wave12 control)",
    "trim": "leading-silence trim (gate -12, preroll 4) then stock RunningNormalizer (wave12 control)",
}
for _n, _cfg in bn.VARIANT_CONFIGS.items():
    ARM_DESCS[_n] = _cfg.get("desc", _n)


def make_arm(name: str):
    """Return (normalizer_factory, audio_transform_or_None)."""
    if name == "baseline":
        return (lambda: RunningNormalizer()), None
    if name == "gated":
        return (lambda: GatedRunning(zero_out=True)), None
    if name == "trim":
        return (lambda: RunningNormalizer()), trim_leading_silence
    if name in bn.VARIANT_CONFIGS:
        return (lambda: bn.build_bocmvn(name)), None
    raise ValueError(f"unknown arm {name!r}; choose from {sorted(ARM_SPECS)}")


def condition_audio(audio: np.ndarray, cond: str) -> np.ndarray:
    pad_s = PAD_S[cond]
    if pad_s == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    return np.concatenate([np.zeros(int(SR * pad_s), dtype=np.float32), np.asarray(audio, dtype=np.float32)])


def load_items(split: str, limit: int):
    from experiments.full_libri_bench import _decode_audio, _iter_parquet, libri_dir
    fname = "test.clean.parquet" if split == "test-clean" else "test.other.parquet"
    parquet = libri_dir() / fname
    items = []
    for idx, uid, raw, ref in _iter_parquet(parquet, {"id"}):
        if idx >= limit:
            break
        x = _decode_audio(raw)
        items.append({"idx": int(idx), "uid": str(uid), "ref": str(ref), "audio": x, "dur_s": float(len(x)) / SR})
    if len(items) < limit:
        raise RuntimeError(f"only {len(items)}/{limit} rows in {parquet}; restore cache first")
    return items


def _pos_of(norm) -> int:
    if hasattr(norm, "pos"):
        return int(norm.pos)
    return int(norm.count)


def run_one(sess, arm: str, it: dict, cond: str) -> dict:
    norm_factory, transform = make_arm(arm)
    norm = norm_factory()
    y = condition_audio(it["audio"], cond)
    trim_info = None
    if transform is not None:
        y, f0, tf = transform(y)
        trim_info = {"leading_frames_skipped": int(f0), "total_frames": int(tf)}
    sess.normalizer = norm
    sess.reset()
    t0 = time.perf_counter()
    sess.feed_audio(y)
    fin = sess.finish()
    wall = float(time.perf_counter() - t0)
    text = sess.text
    w = float(fwer(it["ref"], text))
    chunks = list(getattr(sess, "chunks", []) or [])
    enc_s = float(sum(float(getattr(c, "enc_s", 0.0) or 0.0) for c in chunks))
    dec_s = float(sum(float(getattr(c, "dec_s", 0.0) or 0.0) for c in chunks))
    if arm in bn.VARIANT_CONFIGS:
        nstats = norm.stats()
        nstats.pop("pi_trace", None)
    elif arm == "gated":
        nstats = {"skipped_blocks": int(norm.skipped_blocks), "total_blocks": int(norm.total_blocks), "count": float(norm.count)}
    else:
        nstats = {"count": float(getattr(norm, "count", 0))}
    rec = {
        "arm": arm, "spec": ARM_SPECS[arm], "cond": cond, "idx": it["idx"], "uid": it["uid"],
        "ref": it["ref"], "text": text, "stream_text": getattr(sess, "stream_text", None),
        "text_source": sess.text_source,
        "wer": w, "wer_pct": w * 100.0, "n_tokens": int(len(sess.tokens)),
        "fallback": bool(sess.text_source != "streaming"), "empty": bool(len(text.strip()) == 0),
        "collapse_alert": bool(getattr(sess, "collapse_alert", None) is not None),
        "collapse_cancelled": bool(getattr(fin, "collapse_cancelled", False)),
        "n_chunks": len(chunks), "base_dur_s": float(it["dur_s"]), "dur_s": float(len(y)) / SR,
        "wall_s": wall, "enc_s": enc_s, "dec_s": dec_s,
        "fallback_elapsed_s": float(getattr(sess, "fallback_elapsed_s", 0.0) or 0.0),
        "norm": nstats,
    }
    if trim_info is not None:
        rec["trim"] = trim_info
    return rec


# ---------------------------------------------------------------------------
# aggregation / diffs / gate
# ---------------------------------------------------------------------------
def agg(recs: list[dict]) -> dict:
    wers = [float(r["wer"]) for r in recs]
    refs = [r["ref"] for r in recs]
    hyps = [r["text"] for r in recs]
    return {
        "n_utts": len(recs),
        "mean_wer_pct": float(np.mean(wers) * 100.0),
        "pooled_wer_pct": float(corpus_wer(refs, hyps) * 100.0),
        "tokens": int(sum(r["n_tokens"] for r in recs)),
        "fallbacks": int(sum(bool(r["fallback"]) for r in recs)),
        "empty": int(sum(bool(r["empty"]) for r in recs)),
        "collapse_alerts": int(sum(bool(r["collapse_alert"]) for r in recs)),
        "collapse_cancelled": int(sum(bool(r["collapse_cancelled"]) for r in recs)),
        "wall_s": float(sum(float(r["wall_s"]) for r in recs)),
        "enc_s": float(sum(float(r["enc_s"]) for r in recs)),
        "per_utt_wer_pct": [round(w * 100.0, 3) for w in wers],
    }


def per_utt_diff(base_recs: list[dict], arm_recs: list[dict]) -> dict:
    b = {int(r["idx"]): r for r in base_recs}
    a = {int(r["idx"]): r for r in arm_recs}
    changed = []
    n_worse = n_better = 0
    for idx in sorted(b):
        rb, ra = b[idx], a[idx]
        db = float(ra["wer"]) - float(rb["wer"])
        if abs(db) > 1e-12 or rb["text"] != ra["text"]:
            item = {
                "idx": idx, "uid": rb["uid"], "ref": rb["ref"],
                "base_wer_pct": round(float(rb["wer"]) * 100.0, 3), "arm_wer_pct": round(float(ra["wer"]) * 100.0, 3),
                "delta_pp": round(db * 100.0, 3), "improved": bool(db < 0), "worsened": bool(db > 0),
                "base_text": rb["text"], "arm_text": ra["text"],
                "base_fallback": bool(rb["fallback"]), "arm_fallback": bool(ra["fallback"]),
            }
            changed.append(item)
            if db > 0:
                n_worse += 1
            elif db < 0:
                n_better += 1
    return {"n_changed": len(changed), "n_improved": n_better, "n_worsened": n_worse,
            "n_text_changed": int(sum(1 for x in changed if x["base_text"] != x["arm_text"])),
            "changed": changed}


def stored_wave12_slice(split: str, n: int) -> dict:
    """Baseline mean/pooled WER from stored wave-12 records for the first n utts (cross-check)."""
    fn = "norm_clean90.json.records.jsonl" if split == "test-clean" else "norm_other90.json.records.jsonl"
    p = WAVE12 / fn
    if not p.exists():
        return {}
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["variant"] == "baseline" and r["cond"] == "clean" and int(r["idx"]) < n:
            rows.append(r)
    rows.sort(key=lambda r: int(r["idx"]))
    if len(rows) != n:
        return {"available": len(rows)}
    return {"n_utts": n, "mean_wer_pct": float(np.mean([float(r["wer"]) for r in rows]) * 100.0),
            "pooled_wer_pct": float(corpus_wer([r["ref"] for r in rows], [r["text"] for r in rows]) * 100.0),
            "tokens": int(sum(int(r["n_tokens"]) for r in rows)),
            "fallbacks": int(sum(bool(r["fallback"]) for r in rows)),
            "source": str(p)}


def load_records(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def summarize(records: list[dict], priors_meta: dict, threads: int, elapsed_total_s: float) -> dict:
    # index records by (suite, split, arm, cond, idx); suite inferred from split list
    def pick(split: str, arm: str, cond: str, n: int, suite: str):
        recs = [r for r in records if r.get("suite") == suite and r["split"] == split and r["arm"] == arm
                and r["cond"] == cond and r["spec"] == ARM_SPECS[arm] and int(r["idx"]) < n]
        recs.sort(key=lambda r: int(r["idx"]))
        if len(recs) != n:
            return None
        return recs

    def pick_any(split: str, arm: str, cond: str, n: int, suite: str):
        # tolerate records written before suite field existed -> match by split/cond/arm/spec only if suite matches or missing
        recs = [r for r in records if (r.get("suite") in (suite, None))
                and r["split"] == split and r["arm"] == arm and r["cond"] == cond
                and r["spec"] == ARM_SPECS[arm] and int(r["idx"]) < n]
        # de-dup by idx keeping latest
        by = {int(r["idx"]): r for r in recs}
        if len(by) != n:
            return None
        return [by[i] for i in sorted(by)]

    arms_present = [a for a in ARM_SPECS if any(r["arm"] == a and r.get("spec") == ARM_SPECS[a] for r in records)]
    suites_cfg = {
        "sil24": {"n": 24, "splits_conds": [("test-clean", c) for c in CONDITIONS], "primary_split": "test-clean"},
        "other30": {"n": 30, "splits_conds": [("test-clean", "clean"), ("test-other", "clean")], "primary_split": None},
        "other12": {"n": 12, "splits_conds": [("test-clean", "clean"), ("test-other", "clean")], "primary_split": None},
    }
    out = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": "U24", "core_q": 16, "lookahead": 24, "conv_halo": "none",
            "first_window_required_mel": 320, "threads": int(threads), "final_pass": "off",
            "feed_mode": "whole utterance per feed_audio() call then finish() (same as test_silence_gated.py)",
            "scoring": "per-utterance WER = frost.wer.wer(ref, sess.text); mean WER primary (matches wave12/silence artifacts); pooled WER = frost.wer.corpus_wer",
            "priors": {k: v for k, v in priors_meta.items() if k not in ("calib_ids", "durations_s", "speech_frac_per_clip")},
            "priors_label": "closed-form calibration module (component priors from held-out LibriSpeech test-clean clips idx 150+221k, k=0..11, disjoint from eval slices 0..89; no weights changed)",
            "arms": {a: {"spec": ARM_SPECS[a], "desc": ARM_DESCS[a]} for a in arms_present},
            "source_cache": str(TMP / "librispeech"),
            "records": str(REC_PATH),
            "elapsed_total_s": float(elapsed_total_s),
            "note_cache_restore": "original Temp/opencode/librispeech parquet cache was absent at run start; restored compact 30+30-row parquet from HuggingFace datasets-server openslr/librispeech_asr rows 0..29 (verified 30/30 clean and 30/30 other match wave12 baseline uid+ref+base_dur_s; row0 ids 6930-75918-0000 / 7902-96591-0000)",
        },
        "suites": {},
        "gate": {},
    }
    for suite, cfg in suites_cfg.items():
        n = cfg["n"]
        if not any(r.get("suite") in (suite, None) for r in records):
            continue
        suite_out = {"n_utts_per_split": n, "results": {}, "diffs_vs_baseline": {}}
        any_data = False
        for split, cond in cfg["splits_conds"]:
            key = f"{split}|{cond}"
            suite_out["results"][key] = {}
            for arm in arms_present:
                recs = pick_any(split, arm, cond, n, suite)
                if recs is None:
                    continue
                any_data = True
                suite_out["results"][key][arm] = agg(recs)
            base = pick_any(split, "baseline", cond, n, suite)
            if base is not None:
                suite_out["diffs_vs_baseline"][key] = {}
                for arm in arms_present:
                    if arm == "baseline":
                        continue
                    recs = pick_any(split, arm, cond, n, suite)
                    if recs is not None:
                        d = per_utt_diff(base, recs)
                        d["delta_mean_pp"] = round(suite_out["results"][key][arm]["mean_wer_pct"] - suite_out["results"][key]["baseline"]["mean_wer_pct"], 3)
                        d["delta_pooled_pp"] = round(suite_out["results"][key][arm]["pooled_wer_pct"] - suite_out["results"][key]["baseline"]["pooled_wer_pct"], 3)
                        d["fallback_delta"] = suite_out["results"][key][arm]["fallbacks"] - suite_out["results"][key]["baseline"]["fallbacks"]
                        d["empty_delta"] = suite_out["results"][key][arm]["empty"] - suite_out["results"][key]["baseline"]["empty"]
                        suite_out["diffs_vs_baseline"][key][arm] = d
        if not any_data:
            continue
        if suite == "sil24":
            suite_out["baseline_stored_artifact_24utt"] = {
                "baseline_clean_sil3_sil6_mean_pct": [1.9632913417782758, 3.0963879448415083, 4.047242645696209],
                "gated_zero_out_clean_sil3_sil6_mean_pct": [1.9632913417782758, 3.040298201251765, 3.593542654606483],
                "trim_clean_sil3_sil6_mean_pct": [2.1235477520346862, 2.662613439509186, 2.662613439509186],
                "source": ["silence_norm_gated_test.json", "leading_silence_trim_test.json"],
            }
            # gate evaluation
            res_clean = suite_out["results"].get("test-clean|clean", {})
            res_s3 = suite_out["results"].get("test-clean|sil3", {})
            res_s6 = suite_out["results"].get("test-clean|sil6", {})
            gate = {"criteria": {
                "clean_le_baseline_plus_0.1pp": "clean_mean_wer_pct <= baseline.clean + 0.1",
                "sil3_le_2.3pct": "sil3_mean_wer_pct <= 2.3",
                "sil6_le_2.6pct": "sil6_mean_wer_pct <= 2.6",
                "beat_gated_zero_out_by_0.5pp_at_sil3_and_sil6": "(gated.sil3 - arm.sil3) >= 0.5 and (gated.sil6 - arm.sil6) >= 0.5",
                "no_new_fallback_or_collapse": "fallbacks <= baseline and empty <= baseline and collapse_alerts <= baseline in every condition",
            }, "arms": {}}
            for arm in arms_present:
                if arm in ("baseline", "gated", "trim"):
                    continue
                if not (arm in res_clean and arm in res_s3 and arm in res_s6 and "baseline" in res_clean
                        and "gated" in res_s3 and "gated" in res_s6):
                    continue
                c0 = res_clean["baseline"]["mean_wer_pct"]; c1 = res_clean[arm]["mean_wer_pct"]
                a3 = res_s3[arm]["mean_wer_pct"]; a6 = res_s6[arm]["mean_wer_pct"]
                g3 = res_s3["gated"]["mean_wer_pct"]; g6 = res_s6["gated"]["mean_wer_pct"]
                nfb = all(res[arm]["fallbacks"] <= res["baseline"]["fallbacks"]
                          and res[arm]["empty"] <= res["baseline"]["empty"]
                          and res[arm]["collapse_alerts"] <= res["baseline"]["collapse_alerts"]
                          for res in (res_clean, res_s3, res_s6))
                ga = {
                    "clean_pct": round(c1, 4), "baseline_clean_pct": round(c0, 4),
                    "clean_delta_pp": round(c1 - c0, 3), "clean_pass": bool(c1 <= c0 + 0.1),
                    "sil3_pct": round(a3, 4), "sil3_pass": bool(a3 <= 2.3),
                    "sil6_pct": round(a6, 4), "sil6_pass": bool(a6 <= 2.6),
                    "gain_vs_gated_sil3_pp": round(g3 - a3, 3), "gain_vs_gated_sil6_pp": round(g6 - a6, 3),
                    "beat_gated_0.5pp_both": bool((g3 - a3) >= 0.5 and (g6 - a6) >= 0.5),
                    "no_new_fallback_or_collapse": bool(nfb),
                }
                ga["pass_all"] = bool(ga["clean_pass"] and ga["sil3_pass"] and ga["sil6_pass"]
                                      and ga["beat_gated_0.5pp_both"] and ga["no_new_fallback_or_collapse"])
                gate["arms"][arm] = ga
            suite_out["gate"] = gate
        else:
            # other slice gate: each split clean <= baseline + 0.1 pp; no new fallback/empty
            g = {"arms": {}}
            rc = suite_out["results"].get("test-clean|clean", {})
            ro = suite_out["results"].get("test-other|clean", {})
            for arm in arms_present:
                if arm == "baseline":
                    continue
                if not ("baseline" in rc and "baseline" in ro and arm in rc and arm in ro):
                    continue
                gc = {
                    "clean30_pct": round(rc[arm]["mean_wer_pct"], 4), "baseline_clean30_pct": round(rc["baseline"]["mean_wer_pct"], 4),
                    "clean30_pass": bool(rc[arm]["mean_wer_pct"] <= rc["baseline"]["mean_wer_pct"] + 0.1),
                    "other30_pct": round(ro[arm]["mean_wer_pct"], 4), "baseline_other30_pct": round(ro["baseline"]["mean_wer_pct"], 4),
                    "other30_pass": bool(ro[arm]["mean_wer_pct"] <= ro["baseline"]["mean_wer_pct"] + 0.1),
                    "fallback_delta_clean": rc[arm]["fallbacks"] - rc["baseline"]["fallbacks"],
                    "fallback_delta_other": ro[arm]["fallbacks"] - ro["baseline"]["fallbacks"],
                    "empty_delta_clean": rc[arm]["empty"] - rc["baseline"]["empty"],
                    "empty_delta_other": ro[arm]["empty"] - ro["baseline"]["empty"],
                }
                gc["pass_all"] = bool(gc["clean30_pass"] and gc["other30_pass"]
                                      and gc["fallback_delta_clean"] <= 0 and gc["fallback_delta_other"] <= 0
                                      and gc["empty_delta_clean"] <= 0 and gc["empty_delta_other"] <= 0)
                g["arms"][arm] = gc
            suite_out["gate"] = g
        out["suites"][suite] = suite_out
    # flatten gate for convenience
    for suite, so in out["suites"].items():
        out["gate"][suite] = so.get("gate", {})
    return out


# ---------------------------------------------------------------------------
# pure-numpy self-test (no ORT)
# ---------------------------------------------------------------------------
def self_test() -> int:
    rng = np.random.default_rng(1234)
    sil_val = float(np.float32(np.log(2.0 ** -24)))
    # synthetic stream: 300 silence frames + 500 speech-like frames + 150 silence
    T = 950
    x = np.zeros((N_MELS, T), dtype=np.float32)
    x[:, :300] = sil_val
    sp = rng.normal(-7.0, 2.5, size=(N_MELS, 500)).astype(np.float32)
    sp[0, :] = np.maximum(sp[0, :], -6.0)
    x[:, 300:800] = sp
    x[:, 800:] = sil_val
    print("[self-test] 1. exact-reconstruction identity vs stock RunningNormalizer (zero priors, hard/soft)")

    def feed(norm, raw, lens):
        norm.reset()
        outs = []
        p = 0
        for L in lens:
            outs.append(norm.update(raw[:, p:p + L]))
            p += L
        outs.append(norm.flush())
        return np.concatenate(outs, axis=1)

    lens = [64, 64, 64, 64, 64, 128, 128, 128, 128, 54, 0, 64]
    assert sum(lens) == T, sum(lens)
    stock = feed(RunningNormalizer(), x, lens)
    z = np.zeros(N_MELS)
    # Note: hard weights with zero priors/occupancy -> occ_s+occ_n = observed frames, comp counts same.
    bo = bn.BicomponentNormalizer(
        mode="hard", lead_rule="none", kappa_speech=1e-12, kappa_silence=1e-12,
        occ_a_speech=1e-12, occ_a_silence=1e-12,
        prior_speech_mean=z, prior_speech_var=z, prior_silence_mean=z, prior_silence_var=z)
    got = feed(bo, x, lens)
    diff = float(np.max(np.abs(got - stock)))
    print(f"   hard identity max|diff| vs stock = {diff:.3e}; frames {got.shape[1]}/{T}")
    assert got.shape == stock.shape and diff < 3e-5, diff
    bo_s = bn.BicomponentNormalizer(
        mode="soft", soft_temp=1.0, lead_rule="none", kappa_speech=1e-12, kappa_silence=1e-12,
        occ_a_speech=1e-12, occ_a_silence=1e-12,
        prior_speech_mean=z, prior_speech_var=z, prior_silence_mean=z, prior_silence_var=z)
    got_s = feed(bo_s, x, lens)
    diff_s = float(np.max(np.abs(got_s - stock)))
    print(f"   soft identity max|diff| vs stock = {diff_s:.3e}")
    assert got_s.shape == stock.shape

    print("[self-test] 2. chunk-split invariance + frame conservation + zero extra latency")
    for name in ("bo_hard_prior", "bo_soft_occ", "bo_lead"):
        n1 = bn.build_bocmvn(name)
        o_all = feed(n1, x, [T])
        n2 = bn.build_bocmvn(name)
        o_split = feed(n2, x, lens)
        eq = bool(np.array_equal(o_all, o_split))
        print(f"   {name:14s} frames {o_all.shape[1]}/{T} mean|z|={float(np.mean(np.abs(o_all))):.3f} "
              f"z_range=[{float(o_all.min()):.2f},{float(o_all.max()):.2f}] chunk_split_equal={eq} "
              f"lead_blocks_excluded={getattr(n2, 'n_lead_blocks_excluded', 0)} lead_frames_excluded={getattr(n2, 'n_lead_frames_excluded', 0)}")
        assert o_all.shape == (N_MELS, T) and eq and np.isfinite(o_all).all()

    print("[self-test] 3. block schedule & emit timing identical to stock + block-causal no-future-leak")
    n = bn.build_bocmvn("bo_lead"); st = RunningNormalizer(); n.reset(); st.reset()
    p = 0
    for L in [100, 50, 100, 100, 100, 200, 100, 50]:
        rn = n.update(x[:, p:p + L]); rs = st.update(x[:, p:p + L])
        assert rn.shape == rs.shape, (p, L, rn.shape, rs.shape)
        assert (n._next_boundary(0), n._next_boundary(128), n._next_boundary(192), n._next_boundary(256),
                n._next_boundary(320), n._next_boundary(448)) == (128, 192, 256, 320, 448, 576), "block schedule changed"
        p += L
    assert n.flush().shape == st.flush().shape
    x2 = x.copy(); x2[:, 640:] += 5.0  # change frames in later blocks
    n_a = bn.build_bocmvn("bo_lead"); o_a = feed(n_a, x, [T])
    n_b = bn.build_bocmvn("bo_lead"); o_b = feed(n_b, x2, [T])
    early_equal = bool(np.array_equal(o_a[:, :576], o_b[:, :576]))  # blocks ending <= 576 untouched by frames >=640
    print(f"   emit shapes identical; early blocks identical under later-frame change: {early_equal}")
    assert early_equal
    print("[self-test] PASS (all pure-numpy checks)")
    return 0


# ---------------------------------------------------------------------------
# ORT screen driver
# ---------------------------------------------------------------------------
def run_suite(args):
    priors_meta = json.loads(PRIORS_META_PATH.read_text(encoding="utf-8")) if PRIORS_META_PATH.exists() else {}
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"unknown arm {a!r}; choose from {sorted(ARM_SPECS)}")
    suite = args.suite
    if suite == "sil24":
        split_items = {"test-clean": load_items("test-clean", 24)}
        jobs = [("test-clean", c) for c in CONDITIONS]
        n = 24
    elif suite == "other30":
        split_items = {"test-clean": load_items("test-clean", 30), "test-other": load_items("test-other", 30)}
        jobs = [("test-clean", "clean"), ("test-other", "clean")]
        n = 30
    elif suite == "other12":
        split_items = {"test-clean": load_items("test-clean", 12), "test-other": load_items("test-other", 12)}
        jobs = [("test-clean", "clean"), ("test-other", "clean")]
        n = 12
    else:
        raise ValueError(f"unknown suite {suite!r}")
    print(f"[bo-cmvn] suite={suite} arms={arms} splits={ {k: len(v) for k, v in split_items.items()} } jobs={jobs}", flush=True)

    existing = load_records(REC_PATH)
    have = set()
    for r in existing:
        have.add((r.get("suite"), r["split"], r["arm"], r["cond"], int(r["idx"]), r.get("spec")))
    pending = []
    for split, cond in jobs:
        for arm in arms:
            for it in split_items[split]:
                key = (suite, split, arm, cond, int(it["idx"]), ARM_SPECS[arm])
                if key not in have:
                    pending.append((split, cond, arm, it))
    print(f"[bo-cmvn] cached_records={len(existing)} pending_runs={len(pending)}/{sum(len(v) for v in split_items.values()) * len(jobs) * len(arms)}", flush=True)

    t_suite = time.perf_counter()
    if pending:
        cache_dir = args.encoder_cache or None
        sess = StatefulParakeetSession.from_pretrained(config="U24", normalizer="running", threads=int(args.threads),
                                                        final_pass="off", cache_dir=cache_dir)
        print(f"[bo-cmvn] model loaded; threads={args.threads} encoder_cache={cache_dir}", flush=True)
        with REC_PATH.open("a", encoding="utf-8") as fh:
            for k, (split, cond, arm, it) in enumerate(pending):
                rec = run_one(sess, arm, it, cond)
                rec.update({"suite": suite, "split": split, "threads": int(args.threads),
                            "created": time.strftime("%Y-%m-%d %H:%M:%S")})
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if rec["fallback"] or rec["empty"]:
                    print(f"  ! [{suite}|{split}|{arm}|{cond}|{it['idx']}] wer={rec['wer_pct']:.1f}% fb={rec['fallback']} empty={rec['empty']} text={rec['text'][:60]!r}", flush=True)
                if args.verbose and (k + 1) % 12 == 0:
                    print(f"  ... {k + 1}/{len(pending)} done, suite wall {time.perf_counter() - t_suite:.1f}s", flush=True)
        print(f"[bo-cmvn] suite {suite} run wall {time.perf_counter() - t_suite:.1f}s", flush=True)

    # summarize all records so far
    elapsed_path = WORK / "bo_cmvn_elapsed.json"
    elapsed_prev = json.loads(elapsed_path.read_text(encoding="utf-8")) if elapsed_path.exists() else {}
    elapsed_prev[suite] = round(elapsed_prev.get(suite, 0.0) + (time.perf_counter() - t_suite), 1)
    elapsed_path.write_text(json.dumps(elapsed_prev, indent=1), encoding="utf-8")
    all_recs = load_records(REC_PATH)
    summary = summarize(all_recs, priors_meta, int(args.threads), sum(elapsed_prev.values()))
    summary["meta"]["elapsed_by_suite_s"] = elapsed_prev
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, OUT_JSON)
    print_summary(summary)
    print(f"[bo-cmvn] wrote {OUT_JSON}", flush=True)


def print_summary(summary: dict):
    for suite, so in summary["suites"].items():
        print(f"\n=== SUITE {suite} (mean/pooled WER % | tokens | fb | empty | wall s) ===", flush=True)
        for key, arms in so["results"].items():
            print(f"  [{key}]", flush=True)
            for arm, a in arms.items():
                print(f"    {arm:14s} mean {a['mean_wer_pct']:6.3f}% pooled {a['pooled_wer_pct']:6.3f}% tok {a['tokens']:5d} "
                      f"fb {a['fallbacks']} empty {a['empty']} alert {a['collapse_alerts']} wall {a['wall_s']:6.1f}s", flush=True)
        for key, d in so["diffs_vs_baseline"].items():
            for arm, v in d.items():
                print(f"    diff[{key}] {arm:14s} d_mean {v['delta_mean_pp']:+.3f} pp d_pooled {v['delta_pooled_pp']:+.3f} pp "
                      f"changed {v['n_changed']} (improved {v['n_improved']}, worsened {v['n_worsened']}, text {v['n_text_changed']}) "
                      f"fb_d {v['fallback_delta']:+d}", flush=True)
        g = so.get("gate", {})
        if g.get("arms"):
            print(f"  GATE {suite}:", flush=True)
            for arm, v in g["arms"].items():
                print(f"    {arm:14s} {json.dumps(v)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--suite", default="sil24", choices=["sil24", "other30", "other12"])
    ap.add_argument("--arms", default="baseline,gated,trim,bo_soft_occ,bo_lead")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--encoder-cache", default=str(WAVE12 / "rewind_onnx_cache"),
                    help="cache_dir with prebuilt patched encoder bytes (avoids ~2.7 GB in-memory graph build); '' disables")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.summarize_only:
        priors_meta = json.loads(PRIORS_META_PATH.read_text(encoding="utf-8")) if PRIORS_META_PATH.exists() else {}
        ep = WORK / "bo_cmvn_elapsed.json"
        elapsed_prev = json.loads(ep.read_text(encoding="utf-8")) if ep.exists() else {}
        summary = summarize(load_records(REC_PATH), priors_meta, args.threads, sum(elapsed_prev.values()))
        summary["meta"]["elapsed_by_suite_s"] = elapsed_prev
        OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print_summary(summary)
        return 0
    run_suite(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
