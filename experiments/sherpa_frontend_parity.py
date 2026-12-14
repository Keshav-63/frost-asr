#!/usr/bin/env python3
"""Frontend parity grid: sherpa tokens vs ORT-direct greedy with candidate
frontends, on Monsoon subset. Goal: find the frontend variant whose tokens
match sherpa's own feature pipeline (>=99.5% token match = parity gate).

Variants differ in: fb source (knf-librosa computed vs frontend_hi.pt),
pre-emphasis, Hann periodicity, log guard, variance estimator.
Reference: current torch mel_frontend (expected ~95.6% per prior gate).
"""
import argparse
import difflib
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"
P110 = STT / "models/parakeet110/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"


def read_wav16(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        idx = np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def _norm_tok(t):
    return t.replace("▁", " ")


def collapse(ids, tokens, blank):
    pieces, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            pieces.append(tokens[int(i)])
        prev = i
    return pieces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import sherpa_onnx
    import torch

    from frost.context_engine import _load_frontend_tensors
    from frost.frontend.sherpa_mel import librosa_fb, sherpa_logmel
    from frost.nemo_conformer import mel_frontend

    torch.set_num_threads(1)
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(P110 / "model.int8.onnx"), tokens=str(P110 / "tokens.txt"),
        num_threads=1, decoding_method="greedy_search", provider="cpu")
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(P110 / "model.int8.onnx"), sess_options=so,
                                providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    tokens = [ln.split()[0] for ln in (P110 / "tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    blank = len(tokens) - 1
    fb_t, win_t = _load_frontend_tensors(frontend_path=str(STT / "models/frontend_hi.pt"))
    fb_pt = fb_t[0].numpy() if hasattr(fb_t, "numpy") else np.asarray(fb_t)[0]
    fb_knf = librosa_fb()
    fb_info = {"pt_shape": list(fb_pt.shape), "knf_shape": list(fb_knf.shape),
               "max_abs_diff": float(np.max(np.abs(fb_pt - fb_knf))) if fb_pt.shape == fb_knf.shape else None}
    print("[parity] fb compare:", fb_info, flush=True)

    def ort_tokens(mel):
        outs = sess.run(None, {iname: mel[None].astype(np.float32),
                               lname: np.array([mel.shape[1]], dtype=np.int64)})
        logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"),
                   key=lambda o: o.size)[0]
        return collapse(logp.argmax(-1).tolist(), tokens, blank)

    def torch_mel(x):
        with torch.no_grad():
            return mel_frontend(torch.from_numpy(x), fb_t, win_t,
                                normalize="per_feature").numpy()

    variants = {
        "torch_current": lambda x: torch_mel(x),
        "knf_pop": lambda x: sherpa_logmel(x, fb=fb_knf, normalize="per_feature_pop"),
        "ptfb_pop": lambda x: sherpa_logmel(x, fb=fb_pt, normalize="per_feature_pop"),
        "knf_sample": lambda x: sherpa_logmel(x, fb=fb_knf, normalize="per_feature_sample"),
        "knf_pop_periodic": lambda x: sherpa_logmel(x, fb=fb_knf, normalize="per_feature_pop", periodic=True),
        "knf_pop_nopreemph": lambda x: sherpa_logmel(x, fb=fb_knf, normalize="per_feature_pop", preemph=0.0),
        "knf_pop_guard1e5": lambda x: sherpa_logmel(x, fb=fb_knf, normalize="per_feature_pop", log_guard=1e-5),
        "knf_none": lambda x: sherpa_logmel(x, fb=fb_knf, normalize="none"),
    }
    wavs = sorted((STT / "data/bench/monsoon").glob("*.wav"))[:args.limit]
    agg = {k: {"match_sum": 0.0, "exact": 0, "n": 0} for k in variants}
    rows = []
    for wav in wavs:
        x = read_wav16(wav)
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        ref_toks = [_norm_tok(t) for t in s.result.tokens]
        row = {"id": wav.stem, "ref_n": len(ref_toks), "variants": {}}
        for name, fn in variants.items():
            t0 = time.time()
            toks = [_norm_tok(t) for t in ort_tokens(fn(x))]
            ratio = difflib.SequenceMatcher(None, ref_toks, toks, autojunk=False).ratio()
            exact = toks == ref_toks
            agg[name]["match_sum"] += ratio
            agg[name]["exact"] += int(exact)
            agg[name]["n"] += 1
            row["variants"][name] = {"match": round(ratio, 4), "exact": exact,
                                     "n_toks": len(toks), "wall_s": round(time.time() - t0, 2)}
            print(f"[parity] {wav.stem} {name}: match={ratio:.4f} exact={exact}", flush=True)
        rows.append(row)
    summary = {k: {"mean_match": round(v["match_sum"] / max(1, v["n"]), 4),
                   "exact": v["exact"], "n": v["n"]} for k, v in agg.items()}
    payload = {"fb_compare": fb_info, "summary": summary, "rows": rows,
               "model": "parakeet110-int8"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[parity] SUMMARY", summary, flush=True)
    print(f"[parity] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
