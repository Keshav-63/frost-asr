#!/usr/bin/env python3
"""Sweep pre_encode variants vs ONNX intermediate (corr at pre_encode out)."""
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
COMBOS = [
    ("base_p1_cf", dict(padding=1, reshape_mode="cf", act2=True)),
    ("pad0", dict(padding=0, reshape_mode="cf", act2=True)),
    ("reshape_fc", dict(padding=1, reshape_mode="fc", act2=True)),
    ("noact2", dict(padding=1, reshape_mode="cf", act2=False)),
    ("pad0_fc", dict(padding=0, reshape_mode="fc", act2=True)),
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
    from frost.nemo_conformer import mel_frontend, pre_encode

    wave_np, sr = sf.read(str(WAV), dtype="float32")
    wave = torch.from_numpy(wave_np)
    sd = load_sd()
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    del sd
    gc.collect()
    with torch.no_grad():
        mel = mel_frontend(wave, fb, window)
    mel_np = mel.numpy().copy()
    del fb, window, wave
    gc.collect()

    import onnx
    import onnxruntime as ort

    model = onnx.load(str(ONNX), load_external_data=False)
    pre_name = next(n.output[0] for n in model.graph.node if n.name == "/pre_encode/out/Add")
    del model
    sub_path = "/tmp/sub_pre.onnx"
    onnx.utils.extract_model(str(ONNX), sub_path, ["audio_signal", "length"], [pre_name])
    sess = ort.InferenceSession(sub_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: mel_np[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel_np.shape[1]], dtype=np.int64)}
    ref = sess.run([pre_name], feed)[0][0].astype(np.float64)  # (T,512)
    del sess
    gc.collect()
    print(f"onnx pre ref shape={ref.shape}", flush=True)

    for name, kw in COMBOS:
        with torch.no_grad():
            out = pre_encode(mel, sd_enc, **kw).numpy().astype(np.float64)
        T = min(out.shape[0], ref.shape[0])
        c = float(np.corrcoef(out[:T].ravel(), ref[:T].ravel())[0, 1])
        # also best lag+-2 correlation (temporal shift check)
        best = c
        for lag in (-2, -1, 1, 2):
            if lag > 0:
                a, b = out[lag:T], ref[:T - lag]
            else:
                a, b = out[:T + lag], ref[-lag:T]
            cc = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            best = max(best, cc)
        print(f"{name:14s} T={out.shape[0]} corr={c:.4f} best_lag_corr={best:.4f}", flush=True)
        del out
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
