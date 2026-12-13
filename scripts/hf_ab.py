#!/usr/bin/env python3
"""Single-process A/B/C/D probe of the gated resolve endpoint (status only)."""
import urllib.error
import urllib.request
from pathlib import Path

TOKEN = (Path.home() / ".cache/huggingface/token").read_text().strip()
URL = ("https://huggingface.co/ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
       "/resolve/main/indicconformer_stt_hi_hybrid_rnnt_large.nemo")
print("token_len:", len(TOKEN), "url_len:", len(URL))


def trial(label, make_req, read_n):
    req = make_req()
    print(f"{label}: full_url={req.full_url!r}")
    print(f"{label}: headers={ {k: (v[:12] + '...' if k == 'Authorization' else v) for k, v in req.headers.items()} }")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            chunk = r.read(read_n)
            print(f"{label}: status={r.status} bytes={len(chunk)}")
    except urllib.error.HTTPError as e:
        print(f"{label}: HTTP {e.code}")
    except Exception as e:
        print(f"{label}: error {type(e).__name__}: {str(e)[:120]}")


# A: matrix style (headers dict in constructor), read 128
trial("A matrix-dict", lambda: urllib.request.Request(
    URL, headers={"Authorization": f"Bearer {TOKEN}"}), 128)
# B: download style (add_header after creation), no read beyond open
trial("B add_header", lambda: (lambda r: (r.add_header("Authorization", f"Bearer {TOKEN}"), r)[1])(
    urllib.request.Request(URL)), 1)
# C: fetcher style (dict with custom UA), read 1
trial("C fetcher-style", lambda: urllib.request.Request(
    URL, headers={"Authorization": f"Bearer {TOKEN}", "User-Agent": "frost-asr-fetcher/1.0"}), 1)
# D: repeat A immediately after
trial("D matrix-dict-2", lambda: urllib.request.Request(
    URL, headers={"Authorization": f"Bearer {TOKEN}"}), 128)
