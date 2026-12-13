#!/usr/bin/env python3
"""Read-only VM audit -> artifacts/model_inventory.json + results/environment.json.

Connection parameters come from the environment (never hard-coded secrets):
  FROST_VM_HOST (required), FROST_VM_USER (default keshav),
  FROST_VM_KEY  (path to .pem), FROST_VM_ROOT (default ~/stt-research)

Only read-only remote commands are issued. Model hashes are computed for
the key Phase-1 artifacts only (Indic sherpa export, tokens, candidate-A pt);
sizes for everything under models/ are recorded via stat/du.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (label, relative path) hashed with sha256sum on the VM
HASH_TARGETS = [
    ("indic-sherpa-int8", "models/parismita/hi/model.int8.onnx"),
    ("indic-tokens", "models/parismita/tokens.txt"),
    ("candidate-a-zipformer2-pt", "models/streaming-hi-hinglish/model_p3_epoch15_avg8.pt"),
    ("candidate-a-tokens", "models/streaming-hi-hinglish/tokens.txt"),
]


def ssh(host: str, user: str, key: str | None, remote: str) -> str:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
           "-o", "StrictHostKeyChecking=yes"]
    if key:
        cmd += ["-i", key]
    cmd += [f"{user}@{host}", remote]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        raise RuntimeError(f"ssh failed ({out.returncode}): {out.stderr.strip()[:300]}")
    return out.stdout


def main() -> int:
    host = os.environ.get("FROST_VM_HOST")
    if not host:
        print("FROST_VM_HOST is required (see README)", file=sys.stderr)
        return 2
    user = os.environ.get("FROST_VM_USER", "keshav")
    key = os.environ.get("FROST_VM_KEY") or None
    vm_root = os.environ.get("FROST_VM_ROOT", "~/stt-research")

    probe = ssh(host, user, key,
                "hostname; uname -sm; lscpu | head -25; free -m; df -h ~ | tail -1; "
                f"python3 --version; ls {vm_root}")
    pkgs = ssh(host, user, key,
               f"{vm_root}/venv/bin/python -m pip list 2>/dev/null | "
               "grep -iE '^(torch|onnxruntime|sherpa|transformers|faster|numpy|soundfile|jiwer|onnx|k2|lhotse|nemo)'")
    model_sizes = ssh(host, user, key, f"du -sb {vm_root}/models/* 2>/dev/null")
    nemo_find = ssh(host, user, key,
                    f"find {vm_root}/models -name '*.nemo' 2>/dev/null; find {vm_root} -maxdepth 2 -name '*.nemo' 2>/dev/null; echo END")
    bench_counts = ssh(host, user, key,
                       f"ls {vm_root}/data/bench/mucs/*.wav 2>/dev/null | wc -l; "
                       f"ls {vm_root}/data/smoke/hi/*.wav 2>/dev/null | wc -l; "
                       f"ls {vm_root}/data/bench/monsoon 2>/dev/null | head -3")

    hashes: dict[str, dict] = {}
    for label, rel in HASH_TARGETS:
        out = ssh(host, user, key, f"cd {vm_root} && sha256sum {rel} 2>/dev/null; stat -c %s {rel} 2>/dev/null; echo END")
        lines = [ln for ln in out.splitlines() if ln.strip() and ln.strip() != "END"]
        sha = lines[0].split()[0] if lines and len(lines[0].split()) >= 2 else None
        size = lines[1].strip() if len(lines) > 1 else None
        hashes[label] = {"path": rel, "sha256": sha, "bytes": int(size) if size and size.isdigit() else None}

    sizes = {}
    for line in model_sizes.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            sizes[parts[1].rsplit("/", 1)[-1]] = int(parts[0])

    env = {
        "evidence_status": "MEASURED-LOCAL",
        "probe": probe,
        "relevant_packages": pkgs,
        "bench_counts_raw": bench_counts,
    }
    inv = {
        "evidence_status": "MEASURED-LOCAL",
        "vm_hostname_expected": "keshav-dev-vm",
        "model_dir_bytes": sizes,
        "nemo_files_found": [ln for ln in nemo_find.splitlines() if ln.strip() and ln.strip() != "END"],
        "hashed_artifacts": hashes,
        "notes": [
            "No .nemo expected: gated AI4Bharat checkpoint not present on VM (Phase 1 blocker).",
            "Hashes are of the exported int8/pt artifacts actually on disk, not the HF .nemo.",
        ],
    }
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (ROOT / "artifacts" / "model_inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(f"wrote results/environment.json and artifacts/model_inventory.json")
    print(f"nemo_files_found={inv['nemo_files_found']}")
    for label, h in hashes.items():
        print(f"{label}: bytes={h['bytes']} sha256={(h['sha256'] or 'MISSING')[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
