#!/usr/bin/env python3
"""Print HF token account name (VM only; token stays in its 600 file)."""
import json
import urllib.request
from pathlib import Path

token = (Path.home() / ".cache/huggingface/token").read_text().strip()
req = urllib.request.Request("https://huggingface.co/api/whoami-v2")
req.add_header("Authorization", f"Bearer {token}")
with urllib.request.urlopen(req, timeout=30) as r:
    j = json.loads(r.read().decode())
print("token_account_name:", j.get("name"))
print("token_account_fullname:", j.get("fullname"))
