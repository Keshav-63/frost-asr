#!/usr/bin/env python3
"""Localize replica divergence: pre_encode / layer0 / layer16 / logits vs ONNX."""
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


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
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
    ctc_w = sd["ctc_decoder.decoder_layers.0.weight"].float()[:, :, 0].clone()
    ctc_b = sd["ctc_decoder.decoder_layers.0.bias"].float().clone()
    del sd
    gc.collect()
    with torch.no_grad():
        mel = mel_frontend(wave, fb, window)
        pre = pre_encode(mel, sd_enc)
        print(f"manual pre_encode shape={tuple(pre.shape)}", flush=True)
        x = pre * float(np.sqrt(512))  # /pos_enc/Mul in graph
        layer_outs = {}
        for i in range(17):
            prefix = {k[len(f"layers.{i}."):]: v for k, v in sd_enc.items() if k.startswith(f"layers.{i}.")}
            x = conformer_layer(prefix, x, scale_mode="pre_only")
            if i in (0, 16):
                layer_outs[i] = x.numpy().copy()
        logits_manual = (x @ ctc_w.T + ctc_b).numpy()
    mel_np = mel.numpy().copy()
    del sd_enc, mel, x, ctc_w, ctc_b, fb, window, wave
    gc.collect()

    import onnx

    model = onnx.load(str(ONNX), load_external_data=False)
    want = {}
    for node in model.graph.node:
        if node.name == "/pre_encode/out/Add":
            want["pre"] = node.output[0]
        if node.name == "/layers.0/norm_out/Add_1":
            want["l0"] = node.output[0]
        if node.name == "/layers.16/norm_out/Add_1":
            want["l16"] = node.output[0]
    print("onnx intermediate names:", want, flush=True)

    import onnxruntime as ort

    sub_path = "/tmp/sub_intermediates.onnx"
    out_names_pre = [want[k] for k in ("pre", "l0", "l16") if k in want] + ["logprobs"]
    onnx.utils.extract_model(str(ONNX), sub_path,
                             ["audio_signal", "length"], out_names_pre)
    sess = ort.InferenceSession(sub_path, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: mel_np[None].astype(np.float32),
            sess.get_inputs()[1].name: np.array([mel_np.shape[1]], dtype=np.int64)}
    out_names = [want[k] for k in ("pre", "l0", "l16") if k in want] + ["logprobs"]
    outs = sess.run(out_names, feed)
    res = dict(zip(out_names, outs))
    print(f"manual pre  vs onnx pre : shapes {pre.shape} vs {res[want['pre']].shape} corr={corr(pre.numpy(), res[want['pre']][0]):.4f}", flush=True)
    print(f"manual l0   vs onnx l0  : corr={corr(layer_outs[0], res[want['l0']][0]):.4f}", flush=True)
    print(f"manual l16  vs onnx l16 : corr={corr(layer_outs[16], res[want['l16']][0]):.4f}", flush=True)
    print(f"manual logits vs onnx logprobs: corr={corr(logits_manual, res['logprobs'][0]):.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
