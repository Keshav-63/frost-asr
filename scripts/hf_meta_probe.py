#!/usr/bin/env python3
"""Probe hf_hub metadata for the gated .nemo (status/size/xet presence only)."""
from pathlib import Path

from huggingface_hub import get_hf_file_metadata

TOKEN = (Path.home() / ".cache/huggingface/token").read_text().strip()
REPO = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
FILE = "indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo"
URL = f"https://huggingface.co/{REPO}/resolve/main/{FILE}"

try:
    info = get_hf_file_metadata(URL, token=TOKEN)
    print("metadata_ok: True")
    print("size:", info.size)
    print("etag:", info.etag)
    print("xet_hash_present:", bool(getattr(info, "xet_file_data", None)))
    print("location_host_present:", bool(info.location))
except Exception as e:
    print("metadata_ok: False")
    print("error_type:", type(e).__name__)
    print("error:", str(e)[:300])
