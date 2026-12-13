#!/usr/bin/env python3
"""Control probe: README (git) vs .nemo (LFS/Xet) resolve status with VM token."""
import urllib.error
import urllib.request
from pathlib import Path

TOKEN = (Path.home() / ".cache/huggingface/token").read_text().strip()
BASE = "https://huggingface.co/ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large/resolve/main"


def probe(name: str, auth: bool) -> None:
    req = urllib.request.Request(f"{BASE}/{name}")
    if auth:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            chunk = r.read(128)
            print(f"{name} auth={auth}: status={r.status} bytes={len(chunk)}")
    except urllib.error.HTTPError as e:
        print(f"{name} auth={auth}: status={e.code} body={e.read(80).decode(errors='replace')[:80]!r}")
    except Exception as e:
        print(f"{name} auth={auth}: error={type(e).__name__}")


for fname in ["README.md", "indicconformer_stt_hi_hybrid_rnnt_large.nemo"]:
    probe(fname, auth=True)
probe("README.md", auth=False)
