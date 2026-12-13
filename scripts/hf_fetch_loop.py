#!/usr/bin/env python3
"""Background fetcher for the gated .nemo: probe until 200, then download.

HF's gated-Xet resolve flaps between 200/404 across minutes (edge ACL
propagation). Loop: plain GET probe (read 1 byte, close); on 200,
immediately stream the full file to a .part file; verify size+sha256;
rename into place. Token from ~/.cache/huggingface/token, never printed.
"""
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
FILE = "indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo"
URL = f"https://huggingface.co/{REPO}/resolve/main/{FILE}"
EXPECTED_BYTES = 523_192_320
EXPECTED_SHA256 = "7cad1308751a56aed1fda1f30c9077707b1906a2e04454f92128d327561d9008"
DEST_DIR = Path.home() / "stt-research/models/indic-nemo"
DEST = DEST_DIR / FILE
PART = DEST_DIR / (FILE + ".part")


def headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}", "User-Agent": "frost-asr-fetcher/1.0"}


def probe(token: str) -> bool:
    req = urllib.request.Request(URL, headers=headers(token))
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read(1)
            return r.status == 200
    except urllib.error.HTTPError as e:
        print(f"[fetch] probe HTTP {e.code}", flush=True)
        return False
    except Exception as e:
        print(f"[fetch] probe error {type(e).__name__}", flush=True)
        return False


def download(token: str) -> bool:
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers=headers(token))
    h = hashlib.sha256()
    n = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as r, PART.open("wb") as f:
            if r.status != 200:
                print(f"[fetch] download open status={r.status}", flush=True)
                return False
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
                if n % (128 << 20) < (1 << 20):
                    print(f"[fetch] {n/1e6:.0f} MB / {EXPECTED_BYTES/1e6:.0f} MB", flush=True)
    except Exception as e:
        print(f"[fetch] download failed mid-stream: {type(e).__name__} at {n} bytes", flush=True)
        return False
    ok = n == EXPECTED_BYTES and h.hexdigest() == EXPECTED_SHA256
    print(f"[fetch] bytes={n} sha256_ok={h.hexdigest() == EXPECTED_SHA256}", flush=True)
    if ok:
        PART.replace(DEST)
        print(f"[fetch] DONE -> {DEST}", flush=True)
    return ok


def main() -> int:
    token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    if DEST.exists() and DEST.stat().st_size == EXPECTED_BYTES:
        print("[fetch] already downloaded with correct size", flush=True)
        return 0
    for attempt in range(1, 121):
        print(f"[fetch] attempt {attempt} probe...", flush=True)
        if probe(token):
            print("[fetch] probe 200 -> downloading", flush=True)
            if download(token):
                return 0
        time.sleep(20)
    print("[fetch] exhausted attempts", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
