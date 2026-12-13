#!/usr/bin/env python3
"""G1 supporting measurement: WER of sherpa-greedy vs ORT-direct greedy
(Hindi fb/win frontend) on the same clips. If WERs match within ~0.5pt
despite 95.6% token match, the G1 difference is documented/explained
(kaldi Povey+DC-removal vs torch Hann frontend flips only near-tie tokens).
"""
import argparse
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"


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
    ap.add_argument("--wav-dir", default=str(STT / "data/bench/monsoon"))
    ap.add_argument("--refs", default=str(STT / "data/bench/monsoon_refs.json"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import sherpa_onnx
    import torch

    from frost.context_engine import _load_frontend_tensors
    from frost.nemo_conformer import mel_frontend
    from frost.wer import corpus_wer

    torch.set_num_threads(1)
    onnx_path = str(STT / "models/parismita-en/model.int8.onnx")
    tokens_path = str(STT / "models/parismita-en/tokens.txt")
    tokens = [ln.split()[0] for ln in Path(tokens_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    blank = len(tokens) - 1
    fb, win = _load_frontend_tensors(frontend_path=str(STT / "models/frontend_hi.pt"))

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=onnx_path, tokens=tokens_path, num_threads=1,
        decoding_method="greedy_search", provider="cpu")
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    rows, refs_l, sherpa_hyps, ort_hyps = [], [], [], []
    for wav in wavs:
        x = read_wav16(wav)
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        sherpa_text = s.result.text.strip()
        with torch.no_grad():
            mel = mel_frontend(torch.from_numpy(x), fb, win, normalize="per_feature")
        outs = sess.run(None, {iname: mel.numpy()[None].astype(np.float32),
                               lname: np.array([mel.shape[1]], dtype=np.int64)})
        logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        ids = logp.argmax(-1).tolist()
        pieces, prev = [], None
        for i in ids:
            if i != prev and i != blank:
                pieces.append(tokens[int(i)])
            prev = i
        ort_text = "".join(pieces).replace("▁", " ").strip()
        ref = refs.get(wav.stem, "")
        refs_l.append(ref)
        sherpa_hyps.append(sherpa_text)
        ort_hyps.append(ort_text)
        rows.append({"id": wav.stem, "ref": ref, "sherpa": sherpa_text, "ort": ort_text})
        print(f"[frontend-wer] {wav.stem} sherpa={sherpa_text[:50]!r} ort={ort_text[:50]!r}", flush=True)

    payload = {"evidence_status": "MEASURED-LOCAL (VM solo)",
               "wer_sherpa": round(corpus_wer(refs_l, sherpa_hyps), 4),
               "wer_ort_direct": round(corpus_wer(refs_l, ort_hyps), 4),
               "n": len(rows), "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[frontend-wer] sherpa={payload['wer_sherpa']} ort={payload['wer_ort_direct']} wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
