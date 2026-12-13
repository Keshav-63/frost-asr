#!/usr/bin/env python3
"""Download the gated IndicConformer .nemo via huggingface_hub (Xet-aware).

Token is read from ~/.cache/huggingface/token and never printed.
Target: ~/stt-research/models/indic-nemo/ (configurable via FROST_NEMO_DIR).
Verifies byte size against the known 523,192,320.
"""
import os
from pathlib import Path

EXPECTED = 523_192_320
REPO = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
FILE = "indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo"


def main() -> int:
    token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    try:
        import hf_xet  # noqa: F401
        print("hf_xet: present")
    except ImportError:
        print("hf_xet: MISSING (hub will fall back / may fail on xet files)")
    from huggingface_hub import hf_hub_download

    out_dir = Path(os.environ.get("FROST_NEMO_DIR", str(Path.home() / "stt-research/models/indic-nemo")))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {FILE} -> {out_dir} ...", flush=True)
    path = hf_hub_download(repo_id=REPO, filename=FILE, token=token,
                           local_dir=str(out_dir), resume_download=True)
    size = Path(path).stat().st_size
    print(f"done: {path} bytes={size} expected={EXPECTED} match={size == EXPECTED}")
    return 0 if size == EXPECTED else 1


if __name__ == "__main__":
    raise SystemExit(main())
