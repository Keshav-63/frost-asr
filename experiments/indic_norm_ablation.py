#!/usr/bin/env python3
"""Normalization ablation (offline WER): per_feature vs none vs causal stats.

Mel variants computed from raw logmel of the full utterance:
  per_feature      : utterance mean/std (reference, as trained)
  none             : raw logmel, no normalization
  frozen_2s        : mean/std from first 200 mel frames (2s) applied to all
  causal_running   : per-frame cumulative mean/std up to current frame
Manual replica encoder + Hindi-masked CTC greedy decode.
"""
import argparse
import gc
import json
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile as sf
import torch

HOME = Path.home()
NEMO = HOME / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
HINDI_OFFSET = 1536
BLANK = 5632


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


def decode(enc_out, ctc_w, ctc_b, tokens):
    logits = enc_out @ ctc_w.T + ctc_b
    hindi = logits[:, HINDI_OFFSET:HINDI_OFFSET + 256]
    masked = torch.cat([hindi, logits[:, BLANK:BLANK + 1]], dim=-1)
    ids = masked.argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != 256:
            out.append(tokens[HINDI_OFFSET + i] if (HINDI_OFFSET + i) < len(tokens) else "?")
        prev = i
    return "".join(out).replace("▁", " ").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(HOME / "stt-research/data/bench/mucs"))
    ap.add_argument("--refs", default=str(HOME / "stt-research/data/bench/mucs_refs.json"))
    ap.add_argument("--tokens", default=str(HOME / "stt-research/models/parismita/tokens.txt"))
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from frost.nemo_conformer import encoder_forward, mel_frontend
    from frost.wer import corpus_wer

    fb, window, sd_enc, ctc_w, ctc_b = load_all()
    tokens = [ln.split()[0] for ln in Path(args.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    variants = ["per_feature", "none", "frozen_2s", "causal_running"]
    per_v = {v: {"refs": [], "hyps": []} for v in variants}
    rows = []
    for wav in wavs:
        ref = refs.get(wav.stem, "")
        wave = torch.from_numpy(sf.read(str(wav), dtype="float32")[0])
        with torch.no_grad():
            raw = mel_frontend(wave, fb, window, normalize="none")  # (80,T) logmel
            mels = {}
            mels["none"] = raw
            mels["per_feature"] = mel_frontend(wave, fb, window, normalize="per_feature")
            mu2 = raw[:, :200].mean(dim=1, keepdim=True)
            sd2 = raw[:, :200].std(dim=1, keepdim=True).clamp(min=1e-5)
            mels["frozen_2s"] = (raw - mu2) / sd2
            # causal running mean/std (cumulative, unbiased after frame>=2)
            csum = torch.cumsum(raw, dim=1)
            csq = torch.cumsum(raw * raw, dim=1)
            idx = torch.arange(1, raw.shape[1] + 1, dtype=torch.float32)[None, :]
            mean_r = csum / idx
            var_r = (csq / idx - mean_r ** 2).clamp(min=1e-10) * (idx / (idx - 1).clamp(min=1))
            mels["causal_running"] = (raw - mean_r) / var_r.sqrt()
            row = {"id": wav.stem, "ref": ref}
            for v in variants:
                hyp = decode(encoder_forward(sd_enc, mels[v]), ctc_w, ctc_b, tokens)
                per_v[v]["refs"].append(ref)
                per_v[v]["hyps"].append(hyp)
                row[v] = hyp
        rows.append(row)
        print(f"[norm] {wav.name} per_feature={row['per_feature'][:40]!r} none={row['none'][:40]!r}", flush=True)
        del raw, mels, wave
        gc.collect()

    summary = {}
    for v in variants:
        summary[v] = {"n": len(per_v[v]["refs"]), "wer": round(corpus_wer(per_v[v]["refs"], per_v[v]["hyps"]), 4)}
        print(f"[norm] SUMMARY {v}: {summary[v]}", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"evidence_status": "MEASURED-LOCAL (VM, manual replica)", "summary_wer": summary, "rows": rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[norm] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
