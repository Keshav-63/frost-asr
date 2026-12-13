#!/usr/bin/env python3
"""Aggregate probe_density_whisper rows by layer x distance-bucket.

Usage: python scripts/summarize_probe.py results/probe_base.json
Weights buckets by n_pos (utterances contribute unequally). Also prints
the all-history (all buckets merged) fraction changed at the deepest layer,
which is the pre-registered density statistic for the kill criterion.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(f"model={data['model']} layers={data.get('n_layers', 'final-only')} append_ms={data['append_ms']} "
          f"peak_rss_mb={data['peak_rss_mb']} evidence={data['evidence_status']}")
    agg: dict[tuple[int, str], dict] = defaultdict(lambda: {"n": 0, "rel": 0.0, "gt1": 0.0, "gt5": 0.0, "cos": 0.0})
    for r in data["rows"]:
        a = agg[(r["layer"], r["bucket"])]
        a["n"] += r["n_pos"]
        a["rel"] += r["mean_rel"] * r["n_pos"]
        a["gt1"] += r["frac_rel_gt_1pct"] * r["n_pos"]
        a["gt5"] += r["frac_rel_gt_5pct"] * r["n_pos"]
        a["cos"] += r["frac_cos_lt_099"] * r["n_pos"]
    print(f"{'layer':>5} {'bucket':>8} {'n_pos':>7} {'mean_rel':>9} {'frac>1%':>8} {'frac>5%':>8} {'frac_cos<.99':>12}")
    for (layer, bucket), a in sorted(agg.items()):
        if a["n"]:
            print(f"{layer:>5} {bucket:>8} {a['n']:>7} {a['rel']/a['n']:>9.4f} {a['gt1']/a['n']:>8.3f} {a['gt5']/a['n']:>8.3f} {a['cos']/a['n']:>12.3f}")
    # deepest *encoder* layer: hidden_states index == n_layers (0=embed)
    deep = {b: a for (lay, b), a in agg.items() if lay == data.get("n_layers")}
    if deep:
        n = sum(a["n"] for a in deep.values())
        gt1 = sum(a["gt1"] for a in deep.values()) / n
        gt5 = sum(a["gt5"] for a in deep.values()) / n
        cos = sum(a["cos"] for a in deep.values()) / n
        print(f"DEEPEST layer={data['n_layers']} all-history: n={n} "
              f"frac>1%={gt1:.3f} frac>5%={gt5:.3f} frac_cos<0.99={cos:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
