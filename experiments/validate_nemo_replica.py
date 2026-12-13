#!/usr/bin/env python3
"""Validate manual NeMo replica vs sherpa ONNX export (logit agreement).

Phase 1 (manual): frontend -> encoder -> CTC logits (Hindi slice).
Phase 2 (ORT): sherpa int8 graph on same waveform.
Compare: frame counts, argmax agreement over 257 Hindi classes, Pearson r.
Runs phases sequentially with gc between to fit the 842 MiB VM.
"""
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
    if wave_np.ndim > 1:
        wave_np = wave_np.mean(axis=1)
    assert sr == 16000, sr
    wave = torch.from_numpy(wave_np)

    sd = load_sd()
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v.float() for k, v in sd.items() if k.startswith("encoder.")}
    ctc_w = sd["ctc_decoder.decoder_layers.0.weight"].float()[:, :, 0].clone()  # 5633x512
    ctc_b = sd["ctc_decoder.decoder_layers.0.bias"].float().clone()
    del sd
    gc.collect()

    with torch.no_grad():
        mel = mel_frontend(wave, fb, window)  # per_feature normalized (both paths)
        print(f"mel shape={tuple(mel.shape)} mean={float(mel.mean()):.4f} std={float(mel.std()):.4f}", flush=True)
        mel_np = mel.numpy().copy()
        del fb, window, wave
        enc = encoder_forward(sd_enc, mel)
    del sd_enc, mel
    gc.collect()
    with torch.no_grad():
        logits = (enc @ ctc_w.T + ctc_b).numpy()
    del enc, ctc_w, ctc_b
    gc.collect()
    print(f"manual logits shape={logits.shape}", flush=True)
    manual_hindi = logits[:, HINDI]
    del logits

    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    print("ort inputs:", [(i.name, i.shape) for i in sess.get_inputs()], flush=True)
    print("ort outputs:", [(o.name, o.shape) for o in sess.get_outputs()], flush=True)
    audio = wave_np[None, :].astype(np.float32)
    length = np.array([wave_np.shape[0]], dtype=np.int64)
    # Sherpa graph input is mel features (batch, 80, time), length in mel frames.
    audio = mel_np[None, :, :].astype(np.float32)
    length = np.array([mel_np.shape[1]], dtype=np.int64)
    feed = {sess.get_inputs()[0].name: audio, sess.get_inputs()[1].name: length}
    outs = sess.run(None, feed)
    # pick the largest float output (logits)
    ort_logits = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"),
                     key=lambda o: o.size)
    print(f"ort logits shape={ort_logits.shape}", flush=True)
    ort_hindi = ort_logits[0][:, HINDI].astype(np.float64)

    T = min(manual_hindi.shape[0], ort_hindi.shape[0])
    a = manual_hindi[:T].astype(np.float64)
    b = ort_hindi[:T]
    agree = float((a.argmax(-1) == b.argmax(-1)).mean())
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print(f"T manual={manual_hindi.shape[0]} ort={ort_hindi.shape[0]} compared={T}")
    print(f"argmax_agree={agree:.4f} pearson_r={corr:.4f}")
    print(f"manual_argmax[:20]={a.argmax(-1)[:20].tolist()}")
    print(f"ort_argmax[:20]={b.argmax(-1)[:20].tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
