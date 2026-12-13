#!/usr/bin/env python3
"""FF1-internal localization + graph nodes between pre_encode and layer0."""
import gc
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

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

    # graph structure between pre_encode out and layer0 norm
    import onnx

    model = onnx.load(str(ONNX), load_external_data=False)
    names = [n.name for n in model.graph.node]
    i_pre = names.index("/pre_encode/out/Add")
    i_ff1 = names.index("/layers.0/norm_feed_forward1/ReduceMean")
    print(f"nodes between pre_encode/out and layer0 norm_ff1 (idx {i_pre}..{i_ff1}):")
    for n in model.graph.node[i_pre:i_ff1 + 1]:
        print(f"  {n.op_type:16s} {n.name} in={list(n.input)[:2]}")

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
        mel = nc.mel_frontend(wave, fb, window)
        mel_np = mel.numpy().copy()
        x = nc.pre_encode(mel, sd_enc)
        stages = {"pre": x.numpy().copy(), "pre_scaled_sqrt512": (x * np.sqrt(512)).numpy().copy()}
        ln = nc._ln(l0, "norm_feed_forward1", x)
        stages["ln"] = ln.numpy().copy()
        h1 = F.linear(ln, l0["feed_forward1.linear1.weight"], l0["feed_forward1.linear1.bias"])
        stages["lin1"] = h1.numpy().copy()
        ha = F.silu(h1)
        stages["act"] = ha.numpy().copy()
        h2 = F.linear(ha, l0["feed_forward1.linear2.weight"], l0["feed_forward1.linear2.bias"])
        stages["lin2"] = h2.numpy().copy()
        stages["ff1_resid_half"] = (x + 0.5 * h2).numpy().copy()
        stages["ff1_resid_full"] = (x + h2).numpy().copy()
        stages["ff1_resid_scaled"] = (x * np.sqrt(512) + 0.5 * h2).numpy().copy()
    del sd_enc, l0, mel, wave
    gc.collect()

    want = {}
    for n in model.graph.node:
        if n.name == "/layers.0/norm_feed_forward1/Add_1":
            want["ln"] = n.output[0]
        elif n.name == "/layers.0/feed_forward1/linear1/Add":
            want["lin1"] = n.output[0]
        elif n.name == "/layers.0/feed_forward1/activation/Mul":
            want["act"] = n.output[0]
        elif n.name == "/layers.0/feed_forward1/linear2/Add":
            want["lin2"] = n.output[0]
        elif n.name == "/layers.0/Add":
            want["ff1_resid"] = n.output[0]
        elif n.name == "/pre_encode/out/Add":
            want["pre"] = n.output[0]
    print("want:", want, flush=True)
    sub_path = "/tmp/sub_ff1.onnx"
    onnx.utils.extract_model(str(ONNX), sub_path, ["audio_signal", "length"], list(want.values()))
    import onnxruntime as ort

    sess = ort.InferenceSession(sub_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: mel_np[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel_np.shape[1]], dtype=np.int64)}
    outs = dict(zip(want.keys(), sess.run(list(want.values()), feed)))
    print(f"pre            corr={corr(stages['pre'], outs['pre'][0]):.4f}", flush=True)
    print(f"ln             corr={corr(stages['ln'], outs['ln'][0]):.4f}", flush=True)
    print(f"lin1           corr={corr(stages['lin1'], outs['lin1'][0]):.4f}", flush=True)
    print(f"act            corr={corr(stages['act'], outs['act'][0]):.4f}", flush=True)
    print(f"lin2           corr={corr(stages['lin2'], outs['lin2'][0]):.4f}", flush=True)
    for k in ("ff1_resid_half", "ff1_resid_full", "ff1_resid_scaled"):
        print(f"{k:18s} corr={corr(stages[k], outs['ff1_resid'][0]):.4f}", flush=True)
    print(f"pre_scaled vs ln-graph-input check: corr(pre_scaled vs pre)={corr(stages['pre_scaled_sqrt512'], stages['pre']):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
