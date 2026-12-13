#!/usr/bin/env python3
"""P0 rescuability test (FROST_V2_SPEC §4.4): for each wrong entity the v1
live run produced, dump per-frame top-5 tokens/probs from the EN CTC logits
and check whether the CORRECT token path has non-negligible probability.
If yes -> decoder-side biasing (LM/hotwords) can rescue it. If no -> only a
stronger acoustic model can.

Frontend: Hindi fb/window tensors (proven to reproduce the EN sherpa
transcript exactly on long_en3.wav). Graph: parismita-en ORT directly.
Run on VM:
  PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
    experiments/rescuability_probe.py --wav /tmp/testing_video_english_16k.wav \
    --out results/rescuability.json
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"

# wrong surface word (lowercase) -> candidate correct tokens to probe
TARGETS = {
    "ity": ["▁LED", "LED", "▁led", "led"],
    "u": ["▁UI", "UI", "▁ui", "ui"],
    "eyes": ["▁UIs", "UIs"],
    "fifty": ["▁50", "50"],
    "word": ["▁watt", "watt", "▁W", "W"],
    "gbdi": ["▁DDR", "DDR", "▁GB", "GB"],
    "gbdr": ["▁DDR", "DDR", "▁GB"],
    "media": ["▁Media", "Media", "▁media"],
    "te": ["▁Tek", "Tek"],
    "pentonic": ["▁Pentonic", "Pentonic", "▁pentonic"],
    "se": ["▁series", "series"],
    "lomio": ["▁Loomio", "Loomio", "▁Lumo", "Lumo"],
    "lumo": ["▁Loomio", "Loomio"],
    "loomo": ["▁Loomio", "Loomio"],
    "ummio": ["▁Loomio", "Loomio"],
    "loumio": ["▁Loomio", "Loomio"],
    "loummio": ["▁Loomio", "Loomio"],
}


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--onnx", default=str(STT / "models/parismita-en/model.int8.onnx"))
    ap.add_argument("--tokens", default=str(STT / "models/parismita-en/tokens.txt"))
    ap.add_argument("--nemo", default=str(STT / "models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from frost.context_engine import _load_frontend_tensors
    from frost.nemo_conformer import mel_frontend

    torch.set_num_threads(1)
    tokens = [ln.split()[0] for ln in Path(args.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
    token_to_id = {t: i for i, t in enumerate(tokens)}
    blank = len(tokens) - 1  # 1024 for parismita-en (verified by ctxwin audit)
    fb, win = _load_frontend_tensors(args.nemo)
    x = read_wav16(args.wav)
    t0 = time.perf_counter()
    with torch.no_grad():
        mel = mel_frontend(torch.from_numpy(x), fb, win, normalize="per_feature")
    mel_s = time.perf_counter() - t0

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    t0 = time.perf_counter()
    outs = sess.run(None, {iname: mel.numpy()[None].astype(np.float32),
                           lname: np.array([mel.shape[1]], dtype=np.int64)})
    run_s = time.perf_counter() - t0
    logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
    # log-softmax (graph outputs log-probs; renormalize defensively)
    m = logp.max(axis=-1, keepdims=True)
    p = np.exp(logp - m)
    p /= p.sum(axis=-1, keepdims=True)
    ids = p.argmax(-1)
    frame_s = 0.08  # EN subsampling x8 (ctxwin audit measured)

    # word spans from greedy ids
    words = []  # (text, f0, f1_excl, [token_ids in span])
    cur_text, cur_f0, cur_toks = "", None, []
    prev = None
    for f, tid in enumerate(ids.tolist()):
        if tid != prev and tid != blank:
            piece = tokens[int(tid)]
            if piece.startswith("▁") and cur_text:
                words.append((cur_text, cur_f0, f, cur_toks))
                cur_text, cur_f0, cur_toks = piece[1:], f, [int(tid)]
            else:
                if cur_f0 is None:
                    cur_f0 = f
                cur_text += piece.lstrip("▁")
                cur_toks.append(int(tid))
        prev = tid
    if cur_text:
        words.append((cur_text, cur_f0, len(ids), cur_toks))

    greedy_text = " ".join(w for w, _, _, _ in words)
    occurrences = []
    for wi, (wtext, f0, f1, wtoks) in enumerate(words):
        key = wtext.lower()
        if key not in TARGETS:
            continue
        span_p = p[f0:f1]
        if len(span_p) == 0:
            continue
        peak = int(np.argmin(span_p[:, blank]))  # least-blank frame
        top5_idx = np.argsort(-span_p[peak])[:5]
        top5 = [{"token": tokens[int(j)], "prob": round(float(span_p[peak][j]), 4)} for j in top5_idx]
        # union top tokens over span by max-prob
        span_max = span_p.max(axis=0)
        union_top = np.argsort(-span_max)[:5]
        union = [{"token": tokens[int(j)], "max_prob": round(float(span_max[j]), 4)} for j in union_top]
        cands = []
        for cand in TARGETS[key]:
            if cand in token_to_id:
                cid = token_to_id[cand]
                cands.append({"token": cand, "in_vocab": True,
                              "max_prob_over_span": round(float(span_max[cid]), 4)})
            else:
                cands.append({"token": cand, "in_vocab": False, "max_prob_over_span": 0.0})
        occurrences.append({
            "word_index": wi, "wrong_word": wtext, "frames": [int(f0), int(f1)],
            "time_s": [round(f0 * frame_s, 2), round(f1 * frame_s, 2)],
            "peak_frame": int(f0 + peak),
            "top5_at_peak": top5, "top5_by_span_max": union,
            "correct_candidates": cands,
            "correct_present": any(c["in_vocab"] and c["max_prob_over_span"] >= 0.01 for c in cands),
        })

    payload = {
        "evidence_status": "MEASURED-LOCAL (VM, ORT graph direct, Hindi fb/win frontend)",
        "wav": str(args.wav), "duration_s": round(len(x) / 16000.0, 2),
        "mel_s": round(mel_s, 2), "graph_run_s": round(run_s, 2),
        "vocab_size": len(tokens), "blank_id": blank, "frame_s": frame_s,
        "greedy_text": greedy_text,
        "occurrences": occurrences,
        "note": "correct_present = some candidate token has max prob >= 0.01 somewhere in the wrong word's span",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[rescue] greedy: {greedy_text[:120]}...", flush=True)
    for o in occurrences:
        print(f"[rescue] {o['wrong_word']!r} t={o['time_s']} peak_top5={[(t['token'], t['prob']) for t in o['top5_at_peak']]} "
              f"correct_present={o['correct_present']} cands={o['correct_candidates']}", flush=True)
    print(f"[rescue] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
