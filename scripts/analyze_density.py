#!/usr/bin/env python3
"""Aggregate indic_density rows by variant x layer x bucket (weighted)."""
import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    agg = defaultdict(lambda: {"n": 0, "rel": 0.0, "gt1": 0.0, "gt5": 0.0, "cos": 0.0})
    for r in data["rows"]:
        a = agg[(r["variant"], r["layer"], r["bucket"])]
        a["n"] += r["n_pos"]
        a["rel"] += r["mean_rel"] * r["n_pos"]
        a["gt1"] += r["frac_rel_gt_1pct"] * r["n_pos"]
        a["gt5"] += r["frac_rel_gt_5pct"] * r["n_pos"]
        a["cos"] += r["frac_cos_lt_099"] * r["n_pos"]
    for variant in ("global_norm", "prefix_renorm"):
        print(f"\n=== {variant} ===")
        print(f"{'layer':>5} {'bucket':>9} {'n':>6} {'mean_rel':>9} {'frac>1%':>8} {'frac>5%':>8} {'cos<.99':>8}")
        for (v, layer, bucket), a in sorted(agg.items()):
            if v == variant and layer in (0, 4, 8, 12, 16) and a["n"]:
                print(f"{layer:>5} {bucket:>9} {a['n']:>6} {a['rel']/a['n']:>9.4f} "
                      f"{a['gt1']/a['n']:>8.3f} {a['gt5']/a['n']:>8.3f} {a['cos']/a['n']:>8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
