#!/usr/bin/env python3
"""Find sherpa frontend convention: feed mel variants to ORT graph, decode."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import numpy as np
import soundfile as sf
import torch

from indic_stale import load_all
from sweep_frontend import logmel_variants

HOME = Path.home()
ONNX = HOME / "stt-research/models/parismita/hi/model.int8.onnx"
WAV = HOME / "stt-research/data/bench/mucs/598753_406yMKxIdSDHRf8H_0000.wav"


def decode_ids(logprobs, tokens):
    hindi = logprobs[:, 1536:1792]
    masked = np.concatenate([hindi, logprobs[:, 5632:5633]], axis=-1)
    ids = masked.argmax(-1).tolist()
    pieces, prev = [], None
    for i in ids:
        if i != prev and i != 256:
            pieces.append(tokens[1536 + i])
        prev = i
    return "".join(pieces).replace("▁", " ").strip(), sum(1 for i in ids if i != 256)


def main() -> int:
    torch.set_num_threads(1)
    fb, window, sd_enc, ctc_w, ctc_b = load_all()
    del sd_enc, ctc_w, ctc_b
    tokens = [ln.split()[0] for ln in (HOME / "stt-research/models/parismita/tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    wave = torch.from_numpy(sf.read(str(WAV), dtype="float32")[0])
    variants = logmel_variants(wave, fb, window)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    lname = sess.get_inputs()[1].name
    for name, mel in variants.items():
        feed = {iname: mel.numpy()[None].astype(np.float32),
                lname: np.array([mel.shape[1]], dtype=np.int64)}
        outs = sess.run(None, feed)
        logprobs = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        text, nb = decode_ids(logprobs, tokens)
        print(f"{name:28s} nonblank={nb:3d} text={text[:70]!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
