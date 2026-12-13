#!/usr/bin/env python3
"""G1 parity: ORT-direct greedy (frontend artifact + EN graph) vs sherpa
OfflineRecognizer greedy, token-level match on Monsoon clips (VM, solo).

Token match = LCS(tokens_sherpa, tokens_ort) / max(len_a, len_b), aggregated
over clips. Sherpa tokens from stream.result.tokens; ORT tokens from greedy
argmax collapse (piece lists). Exit 0 iff aggregate match >= 0.995.
"""
import argparse
import json
import sys
import time
import wave
from difflib import SequenceMatcher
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


def ort_tokens(sess, mel, tokens, blank):
    import torch  # noqa: F401  (mel already tensor)

    feed = {sess.get_inputs()[0].name: mel.numpy()[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel.shape[1]], dtype=np.int64)}
    outs = sess.run(None, feed)
    logp = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
    ids = logp.argmax(-1)
    pieces, prev = [], None
    for i in ids.tolist():
        if i != prev and i != blank:
            pieces.append(tokens[int(i)])
        prev = i
    return pieces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(STT / "data/bench/monsoon"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import onnxruntime as ort
    import sherpa_onnx
    import torch

    from frost.context_engine import _load_frontend_tensors
    from frost.nemo_conformer import mel_frontend

    torch.set_num_threads(1)
    onnx_path = str(STT / "models/parismita-en/model.int8.onnx")
    tokens_path = str(STT / "models/parismita-en/tokens.txt")
    tokens = [ln.split()[0] for ln in Path(tokens_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    blank = len(tokens) - 1
    fb, win = _load_frontend_tensors(frontend_path=str(STT / "models/frontend_hi.pt"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=onnx_path, tokens=tokens_path, num_threads=1,
        decoding_method="greedy_search", provider="cpu")

    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    rows = []
    tot_match = tot_max = 0
    for wav in wavs:
        x = read_wav16(wav)
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        sherpa_tokens = list(s.result.tokens)
        with torch.no_grad():
            mel = mel_frontend(torch.from_numpy(x), fb, win, normalize="per_feature")
        ort_toks = ort_tokens(sess, mel, tokens, blank)

        def norm(toks):
            return [t.strip().lstrip("▁").casefold() for t in toks]

        sherpa_n, ort_n = norm(sherpa_tokens), norm(ort_toks)
        sm = SequenceMatcher(None, sherpa_n, ort_n, autojunk=False)
        matched = sum(n for _, _, n in sm.get_matching_blocks())
        denom = max(len(sherpa_tokens), len(ort_toks), 1)
        tot_match += matched
        tot_max += denom
        row = {"id": wav.stem, "sherpa_tokens": len(sherpa_tokens),
               "ort_tokens": len(ort_toks), "matched": int(matched),
               "match": round(matched / denom, 4), "exact": sherpa_n == ort_n}
        if len(rows) < 3:
            row["sherpa_sample"] = sherpa_tokens[:12]
            row["ort_sample"] = ort_toks[:12]
        rows.append(row)
        print(f"[parity] {wav.stem} match={matched/denom:.4f} exact={sherpa_n == ort_n}", flush=True)
    agg = tot_match / max(tot_max, 1)
    payload = {"evidence_status": "MEASURED-LOCAL (VM solo ORT vs sherpa tokens)",
               "aggregate_token_match": round(agg, 5), "n_clips": len(rows),
               "exact_clips": sum(r["exact"] for r in rows), "rows": rows,
               "gate_G1_0995": agg >= 0.995}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[parity] aggregate={agg:.5f} exact_clips={payload['exact_clips']}/{len(rows)} gate={payload['gate_G1_0995']}", flush=True)
    print(f"[parity] wrote {out}", flush=True)
    return 0 if payload["gate_G1_0995"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
