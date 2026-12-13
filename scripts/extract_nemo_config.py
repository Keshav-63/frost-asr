#!/usr/bin/env python3
"""Extract model_config.yaml + member list from a .nemo tar checkpoint.

Usage (VM): python scripts/extract_nemo_config.py <path-to.nemo> <out.yaml>
Prints member table (name, bytes) and the key architecture fields parsed
from the embedded config (layers/heads/conv/preprocessor/vocab/blank).
"""
import sys
import tarfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    nemo_path, out_yaml = Path(sys.argv[1]), Path(sys.argv[2])
    with tarfile.open(str(nemo_path)) as tar:
        members = tar.getmembers()
        print(f"members={len(members)}")
        for m in members:
            print(f"  {m.name}  {m.size}")
        cfg_member = next(m for m in members if m.name.endswith("model_config.yaml"))
        cfg_text = tar.extractfile(cfg_member).read().decode("utf-8", errors="replace")
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(cfg_text, encoding="utf-8")
    print(f"wrote {out_yaml} ({len(cfg_text)} chars)")
    # Key fields only (full config is in the written file)
    keys = ["n_layers", "d_model", "n_heads", "conv_kernel_size", "subsampling",
            "att_context_size", "att_context_style", "conv_context_size",
            "self_attention_model", "features", "normalize", "normalize_type",
            "sample_rate", "vocab_size", "blank_id", "dim", "ff_expansion_factor"]
    for line in cfg_text.splitlines():
        s = line.strip()
        for k in keys:
            if s.startswith(k + ":") or s.startswith(k + " :"):
                print(f"CFG {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
