#!/usr/bin/env python3
"""P0 rescuability v2: piece-path level.

The EN vocab (1024 BPE) has no whole-word tokens for LED/UI/DDR/MediaTek —
correct paths must be measured as token-piece sequences. For each wrong
entity span in the greedy decode, tokenize the correct form (greedy
longest-match over the vocab, lowercase + ▁ word-start) and report each
piece's max prob over the span and the geometric-mean path score.
Run on VM like rescuability_probe.py."""
import argparse
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"

ENTITIES = [
    ("LED", ["ity"], "led"),
    ("UIs", ["u", "eyes"], "uis"),
    ("50-watt", ["fifty", "word"], "50 watt"),
    ("DDR", ["gbdi", "gbdr", "gvi", "gvddr"], "ddr"),
    ("MediaTek Pentonic", ["media", "te", "pentonic", "se", "sever"], "mediatek pentonic"),
    ("Loomio", ["lumo", "lomio", "loomo", "ummio", "loumio", "loummio"], "loomio"),
]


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


def tokenize_word(word: str, vocab: set[str]) -> list[str]:
    """Greedy longest-match tokenization with ▁ word-start prefix."""
    s = "▁" + word.lower()
    pieces, i = [], 0
    while i < len(s):
        found = None
        for j in range(len(s), i, -1):
            if s[i:j] in vocab:
                found = s[i:j]
                break
        if found is None:
            return pieces + [f"<missing:{s[i:]}>"]
        pieces.append(found)
        i += len(found)
    return pieces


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
    vocab = set(tokens)
    token_to_id = {t: i for i, t in enumerate(tokens)}
    blank = len(tokens) - 1
    fb, win = _load_frontend_tensors(args.nemo)
    x = read_wav16(args.wav)
    with torch.no_grad():
        mel = mel_frontend(torch.from_numpy(x), fb, win, normalize="per_feature")

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    outs = sess.run(None, {iname: mel.numpy()[None].astype(np.float32),
                           lname: np.array([mel.shape[1]], dtype=np.int64)})
    logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
    m = logp.max(axis=-1, keepdims=True)
    p = np.exp(logp - m)
    p /= p.sum(axis=-1, keepdims=True)
    ids = p.argmax(-1)

    words = []
    cur_text, cur_f0 = "", None
    prev = None
    for f, tid in enumerate(ids.tolist()):
        if tid != prev and tid != blank:
            piece = tokens[int(tid)]
            if piece.startswith("▁") and cur_text:
                words.append((cur_text, cur_f0, f))
                cur_text, cur_f0 = piece[1:], f
            else:
                if cur_f0 is None:
                    cur_f0 = f
                cur_text += piece.lstrip("▁")
        prev = tid
    if cur_text:
        words.append((cur_text, cur_f0, len(ids)))

    results = []
    for correct, wrong_set, correct_phrase in ENTITIES:
        # find contiguous runs of wrong words
        i = 0
        while i < len(words):
            if words[i][0].lower() in wrong_set:
                j = i
                while j + 1 < len(words) and words[j + 1][0].lower() in wrong_set:
                    j += 1
                f0, f1 = words[i][1], words[j][2]
                span_p = p[f0:f1]
                span_max = span_p.max(axis=0) if len(span_p) else np.zeros(p.shape[1])
                path = []
                for w in correct_phrase.split():
                    path += tokenize_word(w, vocab)
                pieces_info = []
                for piece in path:
                    if piece.startswith("<missing:"):
                        pieces_info.append({"piece": piece, "in_vocab": False, "max_prob": 0.0})
                    else:
                        pieces_info.append({"piece": piece, "in_vocab": True,
                                            "max_prob": round(float(span_max[token_to_id[piece]]), 4)})
                probs = [pi["max_prob"] for pi in pieces_info if pi["in_vocab"]]
                geo = float(np.exp(np.mean(np.log(np.maximum(probs, 1e-9))))) if probs else 0.0
                results.append({
                    "entity": correct, "wrong_words": [w for w, _, _ in words[i:j + 1]],
                    "frames": [int(f0), int(f1)], "time_s": [round(f0 * 0.08, 2), round(f1 * 0.08, 2)],
                    "correct_path": pieces_info,
                    "path_geomean_prob": round(geo, 4),
                    "min_piece_prob": round(min(probs), 4) if probs else 0.0,
                })
                i = j + 1
            else:
                i += 1

    payload = {"evidence_status": "MEASURED-LOCAL (VM, ORT graph direct)",
               "wav": str(args.wav), "greedy_text": " ".join(w for w, _, _ in words),
               "entities": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"[paths] {r['entity']!r} wrong={r['wrong_words']} t={r['time_s']} "
              f"path={[(pi['piece'], pi['max_prob']) for pi in r['correct_path']]} geo={r['path_geomean_prob']}", flush=True)
    print(f"[paths] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
