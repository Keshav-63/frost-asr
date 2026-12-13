#!/usr/bin/env python3
"""Check HF token (from ~/.cache/huggingface/token) + gated repo access.

Prints HTTP status codes only -- never the token itself.
Usage (on VM): python scripts/hf_check.py
"""
import urllib.error
import urllib.request
from pathlib import Path

TOKEN_FILE = Path.home() / ".cache/huggingface/token"
REPO = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
FILE = "indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo"


def call(url: str, token: str, method: str = "GET") -> int:
    req = urllib.request.Request(url, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read(256)
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:  # network etc: report type only
        print(f"  error: {type(e).__name__}")
        return -1


def main() -> int:
    if not TOKEN_FILE.exists():
        print("token file missing")
        return 1
    token = TOKEN_FILE.read_text().strip()
    print(f"token_len={len(token)} prefix_ok={token.startswith('hf_')}")
    print("whoami:", call("https://huggingface.co/api/whoami-v2", token))
    print("repo_info:", call(f"https://huggingface.co/api/models/{REPO}", token))
    print("file_head:", call(f"https://huggingface.co/{REPO}/resolve/main/{FILE}", token, method="HEAD"))
    # Ranged GET: HEAD is unreliable on resolve; 206/200 = accessible,
    # 403/404 = gated access not granted to this account yet.
    req = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/{FILE}")
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Range", "bytes=0-1023")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read(64)
            print("file_range_get:", r.status, "len_hdr:", r.headers.get("Content-Length"))
    except urllib.error.HTTPError as e:
        print("file_range_get:", e.code)
    # Repo tree (filenames/sizes only) to confirm the exact .nemo filename.
    req = urllib.request.Request(f"https://huggingface.co/api/models/{REPO}/tree/main")
    req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            import json as _json

            for item in _json.loads(r.read().decode()):
                print("tree:", item.get("path"), item.get("size"))
    except urllib.error.HTTPError as e:
        print("tree_status:", e.code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
