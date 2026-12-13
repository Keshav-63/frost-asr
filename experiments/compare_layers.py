#!/usr/bin/env python3
"""Per-layer corr curve: manual replica vs ONNX intermediates (all 17 layers)."""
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
    from frost.nemo_conformer import conformer_layer, mel_frontend, pre_encode

    wave_np, sr = sf.read(str(WAV), dtype="float32")
    wave = torch.from_numpy(wave_np)
    sd = load_sd()
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    del sd
    gc.collect()
    manual = {}
    with torch.no_grad():
        mel = mel_frontend(wave, fb, window)
        mel_np = mel.numpy().copy()
        x = pre_encode(mel, sd_enc) * float(np.sqrt(512))
        manual["pre"] = x.numpy().copy()
        for i in range(17):
            prefix = {k[len(f"layers.{i}."):]: v for k, v in sd_enc.items() if k.startswith(f"layers.{i}.")}
            x = conformer_layer(prefix, x)
            manual[i] = x.numpy().copy()
    del sd_enc, mel, wave, x
    gc.collect()

    import onnx
    import onnxruntime as ort

    model = onnx.load(str(ONNX), load_external_data=False)
    want = {"pre": next(n.output[0] for n in model.graph.node if n.name == "/pre_encode/out/Add")}
    for i in range(17):
        nm = f"/layers.{i}/norm_out/Add_1"
        node = next(n for n in model.graph.node if n.name == nm)
        want[i] = node.output[0]
    del model
    sub_path = "/tmp/sub_layers.onnx"
    onnx.utils.extract_model(str(ONNX), sub_path, ["audio_signal", "length"], list(want.values()))
    sess = ort.InferenceSession(sub_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: mel_np[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel_np.shape[1]], dtype=np.int64)}
    outs = sess.run(list(want.values()), feed)
    for k, o in zip(want.keys(), outs):
        print(f"layer {k}: corr={corr(manual[k], o[0]):.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
