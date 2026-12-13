#!/usr/bin/env python3
"""IndicConformer repair-density probe (manual replica, validated 99.5%).

Per layer: encoder(prefix) vs encoder(prefix+320ms), change in old frames.
Two frontend variants:
  A global-norm : mel normalized on full utterance, then truncated
                  (isolates encoder attention effect)
  B prefix-renorm: mel recomputed + renormalized per prefix
                  (true streaming frontend effect incl. normalization drift)
Reports frac>1%/>5% rel-L2, frac cos<0.99, mean rel by distance bucket.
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
BUCKETS = [(0, 2), (2, 6), (6, 15), (15, 40), (40, 10**9)]  # encoder frames (40ms each)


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


def layer_stats(keep_a, keep_b, t_enc_old):
    rows = []
    for (la, xa), (lb, xb) in zip(keep_a, keep_b):
        n = min(xa.shape[0], t_enc_old)
        a0, b0 = xa[:n].float(), xb[:n].float()
        rel = (a0 - b0).norm(dim=-1) / a0.norm(dim=-1).clamp(min=1e-9)
        cos = torch.nn.functional.cosine_similarity(a0, b0, dim=-1)
        for lo, hi in BUCKETS:
            idx = [p for p in range(n) if lo <= (n - 1 - p) < hi]
            if not idx:
                continue
            r, c = rel[idx], cos[idx]
            rows.append({
                "layer": la, "bucket": f"{lo}-{hi if hi < 10**9 else '+'}", "n_pos": len(idx),
                "frac_rel_gt_1pct": round(float((r > 0.01).float().mean()), 4),
                "frac_rel_gt_5pct": round(float((r > 0.05).float().mean()), 4),
                "frac_cos_lt_099": round(float((c < 0.99).float().mean()), 4),
                "mean_rel": round(float(r.mean()), 5),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(HOME / "stt-research/data/bench/mucs"))
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--append-mel", type=int, default=32, help="320ms at 10ms hop")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from frost.nemo_conformer import encoder_forward, mel_frontend

    sd = load_sd()
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    window = sd["preprocessor.featurizer.window"].float().clone()
    sd_enc = {k[len("encoder."):]: v.float() for k, v in sd.items() if k.startswith("encoder.")}
    del sd
    gc.collect()
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    all_rows = []
    for wav in wavs:
        wave_np, sr = sf.read(str(wav), dtype="float32")
        wave = torch.from_numpy(wave_np)
        with torch.no_grad():
            mel_full = mel_frontend(wave, fb, window)  # per_feature, full utt
        T = mel_full.shape[1]
        cut = (T // 2 // args.append_mel) * args.append_mel
        if cut < 200 or cut + args.append_mel >= T:
            print(f"[density] skip {wav.name} T={T}", flush=True)
            continue
        t_enc_old = cut // 4
        variants = {}
        with torch.no_grad():
            # A: global-norm truncated
            ka, kb = [], []
            encoder_forward(sd_enc, mel_full[:, :cut], keep=ka)
            encoder_forward(sd_enc, mel_full[:, :cut + args.append_mel], keep=kb)
            variants["global_norm"] = (ka, kb)
            # B: prefix-renormalized (wave segments; hop=160 samples/frame)
            mel_b1 = mel_frontend(wave[: cut * 160], fb, window)
            mel_b2 = mel_frontend(wave[: (cut + args.append_mel) * 160], fb, window)
            ka2, kb2 = [], []
            encoder_forward(sd_enc, mel_b1, keep=ka2)
            encoder_forward(sd_enc, mel_b2, keep=kb2)
            variants["prefix_renorm"] = (ka2, kb2)
        for vname, (ka_, kb_) in variants.items():
            for r in layer_stats(ka_, kb_, t_enc_old):
                r.update({"wav": wav.name, "variant": vname, "cut_mel": cut, "append_mel": args.append_mel})
                all_rows.append(r)
        print(f"[density] {wav.name} Tmel={T} cut={cut} done", flush=True)
        del mel_full, wave
        gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": "indicconformer-hi manual replica (validated vs sherpa int8: 99.5% argmax)",
               "evidence_status": "MEASURED-LOCAL (VM, 1 thread)", "rows": all_rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[density] wrote {out_path} rows={len(all_rows)}", flush=True)
    # headline print: deepest layer all-history by variant
    for vname in ("global_norm", "prefix_renorm"):
        sel = [r for r in all_rows if r["variant"] == vname and r["layer"] == 16]
        n = sum(r["n_pos"] for r in sel)
        if n:
            gt1 = sum(r["frac_rel_gt_1pct"] * r["n_pos"] for r in sel) / n
            gt5 = sum(r["frac_rel_gt_5pct"] * r["n_pos"] for r in sel) / n
            print(f"[density] {vname} layer16 all-history: n={n} frac>1%={gt1:.3f} frac>5%={gt5:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
