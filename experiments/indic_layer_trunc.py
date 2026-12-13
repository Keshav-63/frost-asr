#!/usr/bin/env python3
"""E1: per-layer truncation sensitivity on the validated Indic replica.

Configs truncate attention right-context and/or causalize depthwise conv,
globally or per layer-range. Metrics vs full-context reference on same mel:
argmax agreement (Hindi 257), final-hidden mean rel-L2, CTC WER (n small).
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
CONFIGS = [
    ("base", {}),
    ("attnR0_all", dict(attn_right=0)),
    ("attnR8_all", dict(attn_right=8)),
    ("attnR32_all", dict(attn_right=32)),
    ("convCausal_all", dict(conv_mode="causal")),
    ("convTrunc_all", dict(conv_mode="trunc")),
    ("convDCC16_all", dict(conv_mode="dcc16")),
    ("convDCC32_all", dict(conv_mode="dcc32")),
    ("attnR8+convTrunc_all", dict(attn_right=8, conv_mode="trunc")),
    ("attnR8_deep>=12", dict(attn_right=8, trunc_from=12)),
    ("attnR8_shallow<5", dict(attn_right=8, trunc_to=5)),
    ("convTrunc_deep>=12", dict(conv_mode="trunc", trunc_from=12)),
    ("convTrunc_shallow<5", dict(conv_mode="trunc", trunc_to=5)),
]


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
    from frost.wer import corpus_wer

    fb, window, sd_enc, ctc_w, ctc_b = load_all()
    tokens = [ln.split()[0] for ln in Path(args.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    agg = {name: {"agree": [], "rel": [], "refs": [], "hyps": []} for name, _ in CONFIGS}
    for wav in wavs:
        wave = torch.from_numpy(sf.read(str(wav), dtype="float32")[0])
        with torch.no_grad():
            mel = mel_frontend(wave, fb, window)
            ref_enc = encoder_forward(sd_enc, mel)
            ref_logits = ref_enc @ ctc_w.T + ctc_b
            ref_masked = torch.cat([ref_logits[:, 1536:1792], ref_logits[:, 5632:5633]], dim=-1)
            ref_ids = ref_masked.argmax(-1)
            for name, kw in CONFIGS:
                enc = ref_enc if name == "base" else encoder_forward(sd_enc, mel, **kw)
                logits = enc @ ctc_w.T + ctc_b
                masked = torch.cat([logits[:, 1536:1792], logits[:, 5632:5633]], dim=-1)
                ids = masked.argmax(-1)
                agree = float((ids == ref_ids).float().mean())
                rel = float(((enc - ref_enc).norm(dim=-1) / ref_enc.norm(dim=-1).clamp(min=1e-9)).mean())
                hyp = decode(ids.tolist(), tokens)
                agg[name]["agree"].append(agree)
                agg[name]["rel"].append(rel)
                agg[name]["refs"].append(refs.get(wav.stem, ""))
                agg[name]["hyps"].append(hyp)
                del enc, logits, masked
            del ref_enc, ref_logits, ref_masked
        print(f"[trunc] {wav.name} done", flush=True)
        del wave, mel
        gc.collect()

    summary = {}
    for name, a in agg.items():
        summary[name] = {
            "argmax_agree_mean": round(sum(a["agree"]) / max(1, len(a["agree"])), 4),
            "hidden_mean_rel_mean": round(sum(a["rel"]) / max(1, len(a["rel"])), 4),
            "wer": round(corpus_wer(a["refs"], a["hyps"]), 4) if a["refs"] else None,
        }
        print(f"[trunc] {name:26s} agree={summary[name]['argmax_agree_mean']:.4f} "
              f"rel={summary[name]['hidden_mean_rel_mean']:.4f} wer={summary[name]['wer']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"evidence_status": "MEASURED-LOCAL (VM, manual replica)", "summary": summary,
               "note": "agree/rel are per-utterance means (frame-weighted within utt approx)"}
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"[trunc] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
