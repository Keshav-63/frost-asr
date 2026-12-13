#!/usr/bin/env python3
"""Stage-wise layer0 localization: manual sub-blocks vs ONNX intermediates."""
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


def corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = min(a.size, b.size)
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def main() -> int:
    torch.set_num_threads(1)
    from frost import nemo_conformer as nc

    wave_np, sr = sf.read(str(WAV), dtype="float32")
    wave = torch.from_numpy(wave_np)
    sd = load_sd()
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    l0 = {k[len("layers.0."):]: v for k, v in sd_enc.items() if k.startswith("layers.0.")}
    del sd
    gc.collect()
    with torch.no_grad():
        mel = mel_np = nc.mel_frontend(wave, fb, window)
        mel_np = mel.numpy().copy()
        x = nc.pre_encode(mel, sd_enc) * float(np.sqrt(512))
        stages = {}
        # FF1 (macaron 0.5)
        r = x
        x1 = r + 0.5 * nc._ffn(l0, "feed_forward1", nc._ln(l0, "norm_feed_forward1", x))
        stages["ff1_resid"] = x1.numpy().copy()
        # Attn block (graph order: FF1 -> Attn -> Conv -> FF2)
        r = x1
        xn = nc._ln(l0, "norm_self_att", x1)
        x2 = r + nc._rel_attention(l0, xn, scale_mode="pre_only")
        stages["attn_resid"] = x2.numpy().copy()
        # Conv block
        r = x2
        x3 = r + nc._conv_module(l0, nc._ln(l0, "norm_conv", x2))
        stages["conv_resid"] = x3.numpy().copy()
        # FF2
        r = x3
        x4 = r + 0.5 * nc._ffn(l0, "feed_forward2", nc._ln(l0, "norm_feed_forward2", x3))
        stages["ff2_resid"] = x4.numpy().copy()
        stages["norm_out"] = nc._ln(l0, "norm_out", x4).numpy().copy()
    del sd_enc, l0, mel, wave
    gc.collect()

    import onnx
    import onnxruntime as ort

    model = onnx.load(str(ONNX), load_external_data=False)
    want = {}
    for n in model.graph.node:
        if n.name == "/layers.0/Add":
            want["ff1_resid"] = n.output[0]
        elif n.name == "/layers.0/Add_1":
            want["attn_resid"] = n.output[0]
        elif n.name == "/layers.0/Add_2":
            want["conv_resid"] = n.output[0]
        elif n.name == "/layers.0/Add_3":
            want["ff2_resid"] = n.output[0]
        elif n.name == "/layers.0/norm_out/Add_1":
            want["norm_out"] = n.output[0]
    print("stage tensor names:", want, flush=True)
    keys = ["ff1_resid", "attn_resid", "conv_resid", "ff2_resid", "norm_out"]
    sub_path = "/tmp/sub_l0.onnx"
    onnx.utils.extract_model(str(ONNX), sub_path, ["audio_signal", "length"], [want[k] for k in keys])
    sess = ort.InferenceSession(sub_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: mel_np[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel_np.shape[1]], dtype=np.int64)}
    outs = sess.run([want[k] for k in keys], feed)
    for k, o in zip(keys, outs):
        print(f"{k:12s} manual vs onnx corr={corr(stages[k], o[0]):.4f} shapes {stages[k].shape} vs {o[0].shape}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
