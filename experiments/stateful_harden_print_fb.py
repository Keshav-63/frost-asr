import json
from pathlib import Path
HD = Path(__file__).resolve().parent
d = json.load(open(HD / "fallback_results.json", encoding="utf-8"))
for g, r in d["groups"].items():
    x = {k: v for k, v in r.items() if k != "flagged"}
    print(g, x, "flagged:", r["flagged"])
print("per collapse:")
for k, r in d["per_collapse"].items():
    print(" ", k, {x: r[x] for x in ("dur_s", "stream_tokens", "stream_wer", "whole_wer", "detected", "flag_chunk", "flag_audio_s", "collapse_start_chunk", "collapse_start_audio_s", "detect_after_collapse_start_s", "fallback_extra_s")})
dd = json.load(open(HD / "probe_long.json", encoding="utf-8"))
print("alt configs:")
for k, v in dd.get("alt_configs", {}).items():
    print(" ", k, {c: (r["tokens"], r["wer"]) for c, r in v.items()})
ps = json.load(open(HD / "probe_sample.json", encoding="utf-8"))
coll = [(k, v) for k, v in ps["items"].items() if v["stream_wer"] > 0.30 and v["whole_wer"] is not None and v["stream_wer"] - v["whole_wer"] > 0.25]
print("sample60_30 items:", len(ps["items"]), "collapses:", [(k, v["stream_wer"], v["whole_wer"]) for k, v in coll])
