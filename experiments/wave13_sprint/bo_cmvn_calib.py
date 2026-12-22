"""Compute BO-CMVN speech/silence component priors from held-out LibriSpeech test-clean clips.

Calibration module (separate from frozen weights): 12 held-out test-clean clips at indices
1000..1011 (disjoint from the eval slices: test-clean idx 0..89 and test-other idx 0..89).
Audio is fetched from the HuggingFace datasets-server rows API for openslr/librispeech_asr
(same source as the restored compact eval cache).  Raw log-mel uses the repo's exact
frontend ``raw_logmel_offline``; speech/silence split uses the production gate
``score = raw.max(axis=0) > GATE_RAW_MEL_MAX (-12.0)``.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(REPO))
from frost.stream.stateful_encoder import GATE_RAW_MEL_MAX, N_MELS, raw_logmel_offline  # noqa: E402

WORK = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode" / "wave13_work"
TMP = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
DATASET = "openslr/librispeech_asr"
# 12 held-out test-clean clips spread across the set (stride 221, offset 150; disjoint from eval 0..89)
IDXS = [150 + 221 * k for k in range(12)]
N_CALIB = len(IDXS)


def fetch(url: str, tries: int = 5) -> bytes:
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "frost-wave13-bocmvn/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 + 2.0 * k)
    raise RuntimeError(f"failed {url}: {last}")


def welford_merge(n, mean, m2, x):
    x = np.asarray(x, dtype=np.float64)
    m = x.shape[1]
    if m == 0:
        return n, mean, m2
    cm = x.mean(axis=1)
    cm2 = ((x - cm[:, None]) ** 2).sum(axis=1)
    if n <= 0:
        return float(m), cm, cm2
    n1 = n + m
    d = cm - mean
    mean = mean + d * (m / n1)
    m2 = m2 + cm2 + d * d * (n * m / n1)
    return float(n1), mean, m2


def main() -> int:
    G = float(GATE_RAW_MEL_MAX)
    ns = nn = 0.0
    ms = np.zeros(N_MELS); m2s = np.zeros(N_MELS)
    mn = np.zeros(N_MELS); m2n = np.zeros(N_MELS)
    n_tot = 0.0; m_tot = np.zeros(N_MELS); m2_tot = np.zeros(N_MELS)
    ids, durs, speech_frac = [], [], []
    for k, off in enumerate(IDXS):
        rows = json.loads(fetch(
            f"https://datasets-server.huggingface.co/rows?dataset={DATASET.replace('/', '%2F')}"
            f"&config=clean&split=test&offset={off}&length=1").decode("utf-8"))
        got = rows["rows"]
        assert len(got) == 1 and int(got[0]["row_idx"]) == off, (off, got)
        row = got[0]["row"]
        au = row["audio"]
        if isinstance(au, list):
            au = au[0]
        raw_bytes = fetch(au["src"])
        x, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        assert int(sr) == 16000
        raw = raw_logmel_offline(np.ascontiguousarray(x, dtype=np.float32)).astype(np.float64)
        score = raw.max(axis=0)
        act = score > G
        ns, ms, m2s = welford_merge(ns, ms, m2s, raw[:, act])
        nn, mn, m2n = welford_merge(nn, mn, m2n, raw[:, ~act])
        n_tot, m_tot, m2_tot = welford_merge(n_tot, m_tot, m2_tot, raw)
        ids.append(row["id"]); durs.append(len(x) / 16000.0); speech_frac.append(float(act.mean()))
        print(f"calib {k}: idx={off} {row['id']} dur={len(x)/16000.0:.2f}s frames={raw.shape[1]} speech_frac={act.mean():.3f}", flush=True)

    var_s = m2s / ns
    var_n = m2n / nn
    var_tot = m2_tot / n_tot
    # digital-silence exact raw log-mel value (also verify with the frontend)
    z = raw_logmel_offline(np.zeros(1600, dtype=np.float32)).astype(np.float64)
    dig = float(z[0, 0])
    assert float(np.ptp(z)) == 0.0
    SIL_VAR_FLOOR = 0.01  # avoid degenerate zero variance for the digital-silence component
    var_n_eff = np.maximum(var_n, SIL_VAR_FLOOR)
    out = dict(
        speech_mean=ms, speech_var=var_s, silence_mean=mn, silence_var=var_n_eff,
        mixed_mean=m_tot, mixed_var=var_tot,
        n_speech=float(ns), n_silence=float(nn), n_total=float(n_tot),
        speech_occ=float(ns / n_tot),
        digital_silence_value=dig, silence_var_floor=SIL_VAR_FLOOR,
    )
    np.savez(WORK / "bo_cmvn_priors.npz", **out)
    # sanity vs existing calib_norm.json mixed stats
    cn = json.loads((TMP / "wave12" / "calib_norm.json").read_text(encoding="utf-8"))["calib"]
    cm = np.asarray(cn["mean"]); cv = np.asarray(cn["var"])
    meta = {
        "source": f"held-out test-clean clips idx {IDXS} (stride 221 offset 150) via datasets-server {DATASET}",
        "calib_idx": IDXS, "calib_ids": ids, "durations_s": durs, "speech_frac_per_clip": speech_frac,
        "n_clips": N_CALIB, "gate": G, "n_speech_frames": float(ns), "n_silence_frames": float(nn),
        "n_total_frames": float(n_tot), "speech_occupancy": float(ns / n_tot),
        "silence_mean_range": [float(mn.min()), float(mn.max())], "digital_silence_value": dig,
        "silence_empirical_var_median": float(np.median(var_n)), "silence_var_floor": SIL_VAR_FLOOR,
        "speech_mean_range": [float(ms.min()), float(ms.max())],
        "speech_var_median": float(np.median(var_s)),
        "compare_to_existing_calib_norm_json": {
            "mean_abs_diff_mixed_mean": float(np.mean(np.abs(m_tot - cm))),
            "mean_abs_diff_mixed_std": float(np.mean(np.abs(np.sqrt(var_tot) - np.sqrt(cv)))),
            "note": "different clip set (disjoint from eval 0..89); close values sanity-check frontend+stats",
        },
        "label": "closed-form calibration module (priors only, no learned weights); disjoint from eval slices",
    }
    (WORK / "bo_cmvn_priors_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("calib_ids", "durations_s", "speech_frac_per_clip")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
