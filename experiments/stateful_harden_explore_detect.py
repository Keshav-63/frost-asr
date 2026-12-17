"""Explore collapse signals & evaluate detector rules on probe_long.json (+ known/synthetic/short)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HD = Path(__file__).resolve().parent
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from frost.wer import corpus_wer, corpus_cer, normalize, _edit_distance  # noqa: E402

d = json.load(open(HD / "probe_long.json", encoding="utf-8"))
items = d["items"]


def is_collapse(rec):
    sw, ww = rec.get("stream_wer"), rec.get("whole_wer")
    return sw is not None and ww is not None and sw > 0.30 and (sw - ww) > 0.25


print("== long probe clips by tag ==")
for tag in ("test-clean_long", "test-other_long", "known", "test-clean_short", "test-other_short", "synthetic"):
    rows = [(k, v) for k, v in items.items() if v["tag"] == tag]
    n = len(rows)
    ncol = sum(1 for k, v in rows if is_collapse(v))
    wers = [v["stream_wer"] for k, v in rows if v["stream_wer"] is not None and v["whole_wer"] is not None]
    refs = [v["ref"] for k, v in rows if v["stream_wer"] is not None and v["whole_wer"] is not None]
    sh = [v["stream_text"] for k, v in rows if v["stream_wer"] is not None and v["whole_wer"] is not None]
    wh = [v["whole_text"] for k, v in rows if v["stream_wer"] is not None and v["whole_wer"] is not None]
    print(f"  {tag:20s} n={n:2d} collapses={ncol} WER stream={corpus_wer(refs, sh)*100 if refs else None:.2f}% whole={corpus_wer(refs, wh)*100 if refs else None:.2f}%")
    if tag in ("test-clean_long", "test-other_long", "known", "synthetic"):
        for k, v in rows:
            print(f"     {k:34s} dur={v['dur_s']:6.2f} chunks={v['n_chunks']:2d} tok={v['stream_tokens']:3d} WER s={v['stream_wer']} w={v['whole_wer']} coll={is_collapse(v)} cos_mean={v['cos_mean']} chunks_tokens={v['chunk_tokens']}")

print("\n== energy / signal distributions ==")
long_good = [(k, v) for k, v in items.items() if v["tag"].endswith("_long") and not is_collapse(v)]
long_bad = [(k, v) for k, v in items.items() if v["tag"].endswith("_long") and is_collapse(v)]
short_good = [(k, v) for k, v in items.items() if v["tag"].endswith("_short")]
syn = [(k, v) for k, v in items.items() if v["tag"] == "synthetic"]


def chunk_stats(rows, idx_list=None):
    out = {k: [] for k in ("raw_mel_max", "raw_mel_mean", "audio_rms", "p_blank_mean", "margin_blank_mean", "frame_norm_mean", "tokens")}
    for r in rows:
        for k in out:
            if r.get(k) is not None:
                out[k].append(r[k])
    return out


def agg(chunks_list):
    vals = {k: [] for k in ("raw_mel_max", "raw_mel_mean", "audio_rms", "p_blank_mean", "margin_blank_mean", "frame_norm_mean", "tokens")}
    for rec in chunks_list:
        cs = chunk_stats(rec["rows"])
        for k in vals:
            vals[k] += cs[k]
    return vals


for label, group in (("long good", [v for k, v in long_good]), ("short good", [v for k, v in short_good])):
    v = agg(group)
    print(f"  {label}: raw_mel_max p1/p10/p50={np.percentile(v['raw_mel_max'],[1,10,50]).round(2)} audio_rms p1/p10/p50={np.percentile(v['audio_rms'],[1,10,50]).round(5)} "
          f"p_blank_mean p10/p50/p90={np.percentile(v['p_blank_mean'],[10,50,90]).round(3)} frame_norm p10/p50/p90={np.percentile(v['frame_norm_mean'],[10,50,90]).round(2)}")
for k, rec in syn:
    v = chunk_stats(rec["rows"])
    print(f"  syn {k:34s} chunks={rec['n_chunks']:2d} raw_mel_max=[{min(v['raw_mel_max']):.2f},{max(v['raw_mel_max']):.2f}] audio_rms=[{min(v['audio_rms']):.6f},{max(v['audio_rms']):.6f}] "
          f"p_blank_mean={(np.mean(v['p_blank_mean']) if v['p_blank_mean'] else None)} tokens={rec['stream_tokens']} chunks_tokens={rec['chunk_tokens']}")
for k, rec in long_bad:
    print(f"  collapse {k}:")
    for r in rec["rows"]:
        print(f"     ch{r['chunk']:2d} t={r['audio_end_s']:5.2f} tok={r['tokens']} cum={r['cum_tokens']:3d} joins={r['n_joins']} blankj={r['n_blank_joins']} pblank={r['p_blank_mean']:.4f} margin={r['margin_blank_mean']:7.2f} pnbmax={r['p_nonblank_max']:.4f} norm={r['frame_norm_mean']:.2f} melmax={r['raw_mel_max']:.2f} rms={r['audio_rms']:.4f}")

print("\n== zero-token chunk run stats on good clips ==")
for label, group in (("long good", [v for k, v in long_good]), ("short good", [v for k, v in short_good]), ("sample60? n/a", []), ("syn", [v for k, v in syn])):
    runs = []
    for rec in group:
        ct = rec["chunk_tokens"]
        mx = cur = 0
        for x in ct:
            if x == 0:
                cur += 1; mx = max(mx, cur)
            else:
                cur = 0
        # ignore final chunk zero-only if it's trailing at utterance end? record all
        runs.append(mx)
    print(f"  {label}: max consecutive zero-token chunks per clip distribution: {sorted(runs)}")
