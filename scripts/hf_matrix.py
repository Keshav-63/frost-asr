#!/usr/bin/env python3
"""Probe request variants against the gated .nemo resolve endpoint."""
import urllib.error
import urllib.request
from pathlib import Path

TOKEN = (Path.home() / ".cache/huggingface/token").read_text().strip()
URL = ("https://huggingface.co/ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
       "/resolve/main/indicconformer_stt_hi_hybrid_rnnt_large.nemo")
CHROME_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")


def probe(label: str, url: str, headers: dict) -> None:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            chunk = r.read(128)
            print(f"{label}: status={r.status} bytes={len(chunk)} ctype={r.headers.get('Content-Type')}")
    except urllib.error.HTTPError as e:
        print(f"{label}: status={e.code}")
    except Exception as e:
        print(f"{label}: error={type(e).__name__}")


auth = {"Authorization": f"Bearer {TOKEN}"}
probe("plain-auth", URL, auth)
probe("download=true", URL + "?download=true", auth)
probe("chrome-ua", URL, {**auth, "User-Agent": CHROME_UA})
probe("chrome-ua+download", URL + "?download=true", {**auth, "User-Agent": CHROME_UA})
probe("frost-ua", URL, {**auth, "User-Agent": "frost-asr-fetcher/1.0"})
probe("no-auth", URL, {})
