#!/usr/bin/env python3
"""Mel-pooling probe (history token-merging precursor, app-level).

Hypothesis: average-pooling mel frames 2x/3x before the encoder halves/thirds
encoder frame count (compute saving in ctxwin replays) if the CTC frame
budget tolerates 80-120 ms encoder frames. Measured on the validated replica
(MUCSx5, same protocol as indic_layer_trunc): WER/CER + encoder wall time.

Configs:
  base          per_feature mel -> encoder (reference)
  pool2_post    per_feature mel -> mean-pool2 -> encoder
  pool2_pre     raw logmel -> mean-pool2 -> per_feature -> encoder
  pool3_post    per_feature mel -> mean-pool3 -> encoder
"""
import argparse
import gc
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile as sf
import torch

HOME = Path.home()
NEMO = HOME / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"


def load_all():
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
        sd = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=True)
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v.float() for k, v in sd.items() if k.startswith("encoder.")}
    ctc_w = sd["ctc_decoder.decoder_layers.0.weight"].float()[:, :, 0].clone()
    ctc_b = sd["ctc_decoder.decoder_layers.0.bias"].float().clone()
    del sd
    gc.collect()
    return fb, window, sd_enc, ctc_w, ctc_b


def decode(masked_ids, tokens):
    pieces, prev = [], None
    for i in masked_ids:
        if i != prev and i != 256:
            pieces.append(tokens[1536 + i])
        prev = i
    return "".join(pieces).replace("▁", " ").strip()


def pool_mean(mel, k):
    t = mel.shape[1] // k * k
    return mel[:, :t].reshape(mel.shape[0], t // k, k).mean(dim=-1)


def per_feature(mel):
    return (mel - mel.mean(dim=1, keepdim=True)) / mel.std(dim=1, keepdim=True).clamp(min=1e-5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(HOME / "stt-research/data/bench/mucs"))
    ap.add_argument("--refs", default=str(HOME / "stt-research/data/bench/mucs_refs.json"))
    ap.add_argument("--tokens", default=str(HOME / "stt-research/models/parismita/tokens.txt"))
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from frost.nemo_conformer import encoder_forward, mel_frontend
    from frost.wer import corpus_cer, corpus_wer

    fb, window, sd_enc, ctc_w, ctc_b = load_all()
    tokens = [ln.split()[0] for ln in Path(args.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    configs = ["base", "pool2_post", "pool2_pre", "pool3_post"]
    agg = {n: {"refs": [], "hyps": [], "enc_s": [], "frames": []} for n in configs}
    for wav in wavs:
        wave = torch.from_numpy(sf.read(str(wav), dtype="float32")[0])
        with torch.no_grad():
            mel_norm = mel_frontend(wave, fb, window, normalize="per_feature")
            mel_raw = mel_frontend(wave, fb, window, normalize="none")
            mels = {
                "base": mel_norm,
                "pool2_post": pool_mean(mel_norm, 2),
                "pool2_pre": per_feature(pool_mean(mel_raw, 2)),
                "pool3_post": pool_mean(mel_norm, 3),
            }
            for name in configs:
                t0 = time.perf_counter()
                enc = encoder_forward(sd_enc, mels[name])
                dt = time.perf_counter() - t0
                logits = enc @ ctc_w.T + ctc_b
                masked = torch.cat([logits[:, 1536:1792], logits[:, 5632:5633]], dim=-1)
                hyp = decode(masked.argmax(-1).tolist(), tokens)
                agg[name]["refs"].append(refs.get(wav.stem, ""))
                agg[name]["hyps"].append(hyp)
                agg[name]["enc_s"].append(dt)
                agg[name]["frames"].append(int(enc.shape[0]))
                del enc, logits, masked
            del mel_norm, mel_raw, mels
        print(f"[melpool] {wav.name} done", flush=True)
        del wave
        gc.collect()

    summary = {}
    for name, a in agg.items():
        summary[name] = {
            "wer": round(corpus_wer(a["refs"], a["hyps"]), 4) if a["refs"] else None,
            "cer": round(corpus_cer(a["refs"], a["hyps"]), 4) if a["refs"] else None,
            "enc_s_mean": round(sum(a["enc_s"]) / max(1, len(a["enc_s"])), 3),
            "enc_frames_mean": round(sum(a["frames"]) / max(1, len(a["frames"])), 1),
        }
        print(f"[melpool] {name:12s} wer={summary[name]['wer']} cer={summary[name]['cer']} "
              f"enc_s={summary[name]['enc_s_mean']} frames={summary[name]['enc_frames_mean']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"evidence_status": "MEASURED-LOCAL (VM, manual replica)", "summary": summary},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"[melpool] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
