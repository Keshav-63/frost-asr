#!/usr/bin/env python3
"""Download gated .nemo using the exact request construction that works
(headers dict in Request constructor, timeout=30 — clone of hf_matrix probe)."""
import hashlib
import urllib.error
import urllib.request
from pathlib import Path

TOKEN = (Path.home() / ".cache/huggingface/token").read_text().strip()
URL = ("https://huggingface.co/ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
       "/resolve/main/indicconformer_stt_hi_hybrid_rnnt_large.nemo")
DEST = Path.home() / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
EXPECTED_BYTES = 523_192_320
EXPECTED_SHA256 = "7cad1308751a56aed1fda1f30c9078077b1906a2e04454f92128d327561d9008"

DEST.parent.mkdir(parents=True, exist_ok=True)
req = urllib.request.Request(URL, headers={"Authorization": f"Bearer {TOKEN}"})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print(f"status={r.status} len={r.headers.get('Content-Length')}", flush=True)
        h = hashlib.sha256()
        n = 0
        with DEST.open("wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
                if n % (128 << 20) < (1 << 20):
                    print(f"  {n/1e6:.0f} MB", flush=True)
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}")
    raise SystemExit(1)
print(f"bytes={n} ok_size={n == EXPECTED_BYTES} sha256={h.hexdigest()} match={h.hexdigest() == EXPECTED_SHA256}")
