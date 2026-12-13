#!/usr/bin/env python3
"""Deeper HF access probe: token auth info + plain GET status. No token printed."""
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TOKEN = (Path.home() / ".cache/huggingface/token").read_text().strip()
REPO = "ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large"
FILE = "indicconformer_stt_hi_hybrid_ctc_rnnt_large.nemo"


def req(url, headers=None, method="GET"):
    r = urllib.request.Request(url, method=method)
    r.add_header("Authorization", f"Bearer {TOKEN}")
    for k, v in (headers or {}).items():
        r.add_header(k, v)
    return r


# 1) whoami: account + auth-type details
try:
    with urllib.request.urlopen(req("https://huggingface.co/api/whoami-v2"), timeout=30) as r:
        j = json.loads(r.read().decode())
    print("whoami_name:", j.get("name"))
    print("auth_keys:", sorted((j.get("auth") or {}).keys()))
    print("auth_type:", (j.get("auth") or {}).get("type"))
    # fine-grained tokens carry a 'fineGrained' / scopes-like structure sometimes
    for k in ("fineGrained", "scopes", "permissions"):
        if k in j or k in (j.get("auth") or {}):
            print(k, ":", str((j.get("auth") or {}).get(k, j.get(k)))[:300])
except urllib.error.HTTPError as e:
    print("whoami_status:", e.code)

# 2) Plain GET on resolve (read 256 bytes then abort)
try:
    with urllib.request.urlopen(req(f"https://huggingface.co/{REPO}/resolve/main/{FILE}"), timeout=30) as r:
        chunk = r.read(256)
        print("plain_get_status:", r.status, "final_host:", urllib.parse.urlparse(r.url).netloc,
              "len_hdr:", r.headers.get("Content-Length"), "first_bytes:", len(chunk))
except urllib.error.HTTPError as e:
    body = e.read(200).decode(errors="replace")
    print("plain_get_status:", e.code, "body:", body[:160].replace("\n", " "))
