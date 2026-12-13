#!/usr/bin/env python3
"""Download specific files from a public HF repo via huggingface_hub."""
import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=args.repo, local_dir=args.out,
                             allow_patterns=args.files)
    print(f"downloaded to {path}")
    for p in sorted(Path(args.out).rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(args.out)} {p.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
