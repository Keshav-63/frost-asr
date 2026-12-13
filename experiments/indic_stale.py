#!/usr/bin/env python3
"""Indic stale-horizon WER test (assembly form) on the manual replica.

Assemble encoder outputs from growing-prefix runs with positions older
than H frozen (same corrected assembly as Whisper stale test), CTC-greedy
decode (Hindi-masked argmax), WER vs full-context reference per horizon.
Mel: per_feature normalized on full utterance (variant A semantics).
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
HORIZONS = [0, 12, 25, 50, 100, None]  # encoder frames (40ms each); None=full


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


def assemble(seq, bounds_mel, horizon):
    """seq: encoder outputs per prefix; bounds_mel: mel length per prefix."""
    if horizon is None:
        return seq[-1].clone()
    assembled = seq[-1].clone()
    locked = 0
    for enc_t, t_mel in zip(seq, bounds_mel):
        t_enc = t_mel // 4
        new_lock = min(enc_t.shape[0], max(locked, t_enc - horizon))
        if new_lock > locked:
            assembled[locked:new_lock] = enc_t[locked:new_lock]
            locked = new_lock
        # variable-length prefixes: only the overlapping tail can be refreshed
        upto = min(enc_t.shape[0], assembled.shape[0])
        if upto > locked:
            assembled[locked:upto] = enc_t[locked:upto]
    return assembled


def ctc_decode(enc_out, ctc_w, ctc_b, tokens):
    logits = enc_out @ ctc_w.T + ctc_b  # (T,5633)
    hindi = logits[:, HINDI_OFFSET:HINDI_OFFSET + 256]
    blank_logits = logits[:, BLANK:BLANK + 1]
    masked = torch.cat([hindi, blank_logits], dim=-1)  # (T,257)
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
    ap.add_argument("--step-mel", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from frost.nemo_conformer import encoder_forward, mel_frontend
    from frost.wer import corpus_wer

    fb, window, sd_enc, ctc_w, ctc_b = load_all()
    tokens = []
    for line in Path(args.tokens).read_text(encoding="utf-8").splitlines():
        if line.strip():
            tokens.append(line.split()[0])
    print(f"tokens={len(tokens)}", flush=True)
    refs = {r["id"]: r["text"] for r in json.loads(Path(args.refs).read_text(encoding="utf-8"))}
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    per_h = {str(h): {"refs": [], "hyps": []} for h in HORIZONS}
    rows = []
    for wav in wavs:
        ref = refs.get(wav.stem, "")
        wave_np, sr = sf.read(str(wav), dtype="float32")
        wave = torch.from_numpy(wave_np)
        with torch.no_grad():
            mel = mel_frontend(wave, fb, window)
            T = mel.shape[1]
            bounds = list(range(args.step_mel, T, args.step_mel)) + [T]
            seq = [encoder_forward(sd_enc, mel[:, :t]) for t in bounds]
        row = {"id": wav.stem, "ref": ref}
        for h in HORIZONS:
            asm = assemble(seq, bounds, h)
            hyp = ctc_decode(asm, ctc_w, ctc_b, tokens)
            per_h[str(h)]["refs"].append(ref)
            per_h[str(h)]["hyps"].append(hyp)
            row[str(h)] = hyp
            del asm
        rows.append(row)
        print(f"[indic-stale] {wav.name} full_hyp={row['None'][:60]!r} H=25={row['25'][:60]!r}", flush=True)
        del seq, mel, wave
        gc.collect()

    summary = {}
    for h, v in per_h.items():
        if v["refs"]:
            summary[h] = {"n": len(v["refs"]), "wer": round(corpus_wer(v["refs"], v["hyps"]), 4)}
        print(f"[indic-stale] SUMMARY H={h}: {summary.get(h)}", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"evidence_status": "MEASURED-LOCAL (VM, manual replica, 1 thread)",
               "summary_wer": summary, "rows": rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[indic-stale] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
