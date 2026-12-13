#!/usr/bin/env python3
"""Stream-download the gated .nemo with retry + Range resume.

HF gated-Xet resolve intermittently returns 404 at open (observed live:
200 on one plain GET, 404 minutes later with the same token). This loops
with backoff, resumes via Range when possible, and verifies size+sha256.
Token read from ~/.cache/huggingface/token (never printed).
"""
import hashlib
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
FILE = "indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo"
URL = f"https://huggingface.co/{REPO}/resolve/main/{FILE}"
EXPECTED_BYTES = 523_192_320
EXPECTED_SHA256 = "7cad1308751a56aed1fda1f30c9078077b1906a2e04454f92128d327561d9008"


def main() -> int:
    token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    print(f"debug token_len={len(token)} token_prefix={token[:6]} url={URL!r}", flush=True)
    out_dir = Path(os.environ.get("FROST_NEMO_DIR", str(Path.home() / "stt-research/models/indic-nemo")))
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / FILE
    h = hashlib.sha256()
    n = dest.stat().st_size if dest.exists() else 0
    if n > 0:
        print(f"resuming from existing {n} bytes (hash recomputed)", flush=True)
        with dest.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    mode = "ab" if n > 0 else "wb"

    for attempt in range(1, 13):
        if n >= EXPECTED_BYTES:
            break
        req = urllib.request.Request(URL)
        req.add_header("Authorization", f"Bearer {token}")
        if n > 0:
            req.add_header("Range", f"bytes={n}-")
        try:
            r = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            print(f"attempt {attempt}: HTTP {e.code} at {n} bytes; backoff 10s", flush=True)
            time.sleep(10)
            continue
        except Exception as e:
            print(f"attempt {attempt}: {type(e).__name__} at {n} bytes; backoff 10s", flush=True)
            time.sleep(10)
            continue
        with r:
            if n > 0 and r.status == 200:
                print("server ignored Range (200): restarting from scratch", flush=True)
                h = hashlib.sha256()
                n = 0
                mode = "wb"
            print(f"attempt {attempt}: status={r.status} streaming from {n} bytes", flush=True)
            with dest.open(mode) as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
                    if n % (64 << 20) < (1 << 20):
                        print(f"  {n/1e6:.0f} MB / {EXPECTED_BYTES/1e6:.0f} MB", flush=True)
            mode = "ab"
        if n < EXPECTED_BYTES:
            print(f"attempt {attempt}: stream ended early at {n} bytes; retrying", flush=True)
            time.sleep(5)

    digest = h.hexdigest() if n == EXPECTED_BYTES else "(incomplete)"
    print(f"bytes={n} expected={EXPECTED_BYTES} size_ok={n == EXPECTED_BYTES}")
    print(f"sha256={digest}")
    print(f"sha256_match={digest == EXPECTED_SHA256}")
    return 0 if n == EXPECTED_BYTES and digest == EXPECTED_SHA256 else 1


if __name__ == "__main__":
    raise SystemExit(main())
