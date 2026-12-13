#!/usr/bin/env python3
"""Sweep attention-internal variants (rel sign, sinusoid, u/v terms)."""
import gc
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

HOME = Path.home()
NEMO = HOME / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
ONNX = HOME / "stt-research/models/parismita/hi/model.int8.onnx"
WAV = HOME / "stt-research/data/bench/mucs/598753_406yMKxIdSDHRf8H_0000.wav"
HINDI = list(range(1536, 1792)) + [5632]
BASE = dict(scale_mode="pre_only", layer_order="conv_first")
COMBOS = [
    ("base", {}),
    ("relflip", dict(rel_sign=-1)),
    ("sinusoid_split", dict(sinusoid_mode="split")),
    ("no_u", dict(use_u=False)),
    ("no_v", dict(use_v=False)),
    ("no_uv", dict(use_u=False, use_v=False)),
]


def load_sd():
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "model_weights.ckpt"
        with tarfile.open(str(NEMO)) as tar:
            m = next(x for x in tar.getmembers() if x.name.endswith("model_weights.ckpt"))
            f = tar.extractfile(m)
            with ckpt.open("wb") as out:
                while True:
                    c = f.read(1 << 20)
                    if not c:
                        break
                    out.write(c)
        return torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=True)


def main() -> int:
    torch.set_num_threads(1)
    from frost.nemo_conformer import encoder_forward, mel_frontend

    wave_np, sr = sf.read(str(WAV), dtype="float32")
    wave = torch.from_numpy(wave_np)
    sd = load_sd()
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v.float() for k, v in sd.items() if k.startswith("encoder.")}
    ctc_w = sd["ctc_decoder.decoder_layers.0.weight"].float()[:, :, 0].clone()
    ctc_b = sd["ctc_decoder.decoder_layers.0.bias"].float().clone()
    del sd
    gc.collect()
    with torch.no_grad():
        mel = mel_frontend(wave, fb, window)
    mel_np = mel.numpy().copy()
    del fb, window, wave
    gc.collect()

    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: mel_np[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel_np.shape[1]], dtype=np.int64)}
    outs = sess.run(None, feed)
    ort_logits = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)
    ort_hindi = ort_logits[0][:, HINDI].astype(np.float64)
    del sess, outs, ort_logits
    gc.collect()

    for name, extra in COMBOS:
        kw = {**BASE, **extra}
        with torch.no_grad():
            enc = encoder_forward(sd_enc, mel, **kw)
            logits = (enc @ ctc_w.T + ctc_b).numpy()[:, HINDI].astype(np.float64)
        T = min(logits.shape[0], ort_hindi.shape[0])
        a, b = logits[:T], ort_hindi[:T]
        agree = float((a.argmax(-1) == b.argmax(-1)).mean())
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        print(f"combo={name:16s} argmax_agree={agree:.4f} pearson_r={corr:.4f}", flush=True)
        del enc, logits
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
