#!/usr/bin/env python3
"""Inspect .nemo checkpoint weights via mmap (metadata only, low RAM).

Extracts model_weights.ckpt from the .nemo tar to a temp file, loads with
torch mmap if supported, prints: total/encoder param counts, encoder_embed
shapes, layer-0 submodule shapes, CTC head shapes. No tensor data is
materialized beyond mmap pages touched by metadata access.
"""
import tarfile
import tempfile
from pathlib import Path


def main() -> int:
    nemo = Path.home() / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "model_weights.ckpt"
        with tarfile.open(str(nemo)) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("model_weights.ckpt"))
            f = tar.extractfile(member)
            with ckpt_path.open("wb") as out:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
        print(f"extracted ckpt bytes={ckpt_path.stat().st_size}")
        import torch

        try:
            sd = torch.load(str(ckpt_path), map_location="cpu", mmap=True, weights_only=True)
            print("loaded with mmap")
        except Exception as e:
            print(f"mmap load failed ({type(e).__name__}: {str(e)[:160]}); loading normally (RAM risk)")
            sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        print(f"total_keys={len(sd)}")
        def numel(v):
            try:
                return int(v.numel())
            except Exception:
                return 0

        total = sum(numel(v) for v in sd.values())
        print(f"total_params={total/1e6:.1f}M")
        for prefix in ["encoder.encoder_embed", "encoder.layers.0", "encoder.layers.16",
                       "aux_ctc.decoder", "decoder.joint", "encoder.ln_final"]:
            sel = [(k, tuple(v.shape)) for k, v in sd.items() if k.startswith(prefix)]
            cnt = sum(numel(sd[k]) for k, _ in sel)
            print(f"\n== {prefix}: {len(sel)} tensors, {cnt/1e6:.2f}M params")
            for k, s in sel[:14]:
                print(f"   {k} {s}")
        enc_total = sum(numel(v) for k, v in sd.items() if k.startswith("encoder."))
        print(f"\nencoder_params={enc_total/1e6:.1f}M")
        # subsampling / embed keys detail
        print("\n== encoder_embed keys ==")
        for k, v in sd.items():
            if "encoder_embed" in k:
                print(f"   {k} {tuple(v.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
