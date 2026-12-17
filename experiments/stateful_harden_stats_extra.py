import json, math, sys
from pathlib import Path
import numpy as np
HD = Path(__file__).resolve().parent
sys.path.insert(0, str(HD))
import analyze_detector as ad
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from frost.wer import corpus_wer, corpus_cer

d = json.load(open(HD / "probe_long.json", encoding="utf-8"))
items = d["items"]
ps = json.load(open(HD / "probe_sample.json", encoding="utf-8"))["items"]

def group_stats(rows, name):
    rr = [v["ref"] for k, v in rows if v.get("ref")]
    def wc(field):
        if not rr: return (None, None)
        return round(corpus_wer(rr, [v[field] for k, v in rows if v.get("ref")]), 4), round(corpus_cer(rr, [v[field] for k, v in rows if v.get("ref")]), 4)
    ws, ww = wc("stream_text"), wc("whole_text")
    coll = [k for k, v in rows if ad.is_collapse(v)]
    print(f"{name:22s} n={len(rows):2d} audio={sum(v['dur_s'] for k,v in rows):7.1f}s collapses={len(coll)} stream={ws[0]*100 if ws[0] is not None else None:.2f}/{ws[1]*100 if ws[1] is not None else None:.2f} "
          f"whole={ww[0]*100 if ww[0] is not None else None:.2f}/{ww[1]*100 if ww[1] is not None else None:.2f}")

long_all = [(k, v) for k, v in items.items() if v["tag"].endswith("_long")]
for tag in ("test-clean_long", "test-other_long"):
    group_stats([(k, v) for k, v in long_all if v["tag"] == tag], tag)
group_stats(long_all, "long_out_all")
group_stats([(k, v) for k, v in long_all if not ad.is_collapse(v)], "long_out_good_only")
group_stats([(k, v) for k, v in items.items() if v["tag"] == "known"], "known_7")
group_stats([(k, v) for k, v in items.items() if v["tag"].endswith("_short")], "short_16")
group_stats([(k, v) for k, v in items.items() if v["tag"] == "synthetic" and v["ref"]], "synth_speech_2")
group_stats(list(ps.items()), "sample60_30")

# good long cos stats & per-clip WER diffs
good = [(k, v) for k, v in long_all if not ad.is_collapse(v)]
cos = np.array([v["cos_mean"] for k, v in good])
print("good long cos_mean min/p10/p50/max:", cos.min().round(3), np.percentile(cos, 10).round(3), np.median(cos).round(3), cos.max().round(3))
diffs = []
for k, v in good:
    diffs.append(v["stream_wer"] - v["whole_wer"])
print("good long stream_wer - whole_wer: mean", round(float(np.mean(diffs)), 4), "max", round(float(np.max(diffs)), 4), "n>0.05:", sum(1 for x in diffs if x > 0.05), "n worse:", sum(1 for x in diffs if x > 1e-9), "n better:", sum(1 for x in diffs if x < -1e-9))

# collapse details
for k, v in long_all + [(k, v) for k, v in items.items() if v["tag"] == "known"]:
    if not ad.is_collapse(v): continue
    z0 = ad.collapse_start(v)
    rows = v["rows"]
    pre_tok = rows[z0 - 1]["cum_tokens"] if z0 and z0 > 0 else 0
    pre_t = rows[z0 - 1]["audio_end_s"] if z0 and z0 > 0 else 0.0
    print(f"collapse {k}: dur={v['dur_s']} chunks={v['n_chunks']} collapse_start_chunk={z0} zero_run_len={v['n_chunks']-z0} "
          f"pre_tokens={pre_tok} pre_t={pre_t:.2f}s pre_rate={pre_tok/max(pre_t,1e-9):.2f} tok/s total_tokens={v['stream_tokens']} overall_rate={v['stream_tokens']/v['dur_s']:.2f} tok/s "
          f"WER s={v['stream_wer']} w={v['whole_wer']} cos_mean={v['cos_mean']} cos_min={v['cos_min']} "
          f"chunk_div_around={[(c['chunk'], c['cos_mean'], c['cos_min'], c['maxabs_max']) for c in v['chunk_div'][max(0,z0-2):min(v['n_chunks'],z0+3)]]}")

# gate sensitivity for Z_K2 + prior
print("gate sensitivity Z_K2:")
for gate in (-14.0, -12.0, -10.0):
    kw = dict(K=2, use_blank=False, W=None, fin_check=False, gate=gate)
    tp = sum(1 for k, v in long_all + [(k, v) for k, v in items.items() if v["tag"] == "known"] if ad.is_collapse(v) and ad.simulate(v, **kw)["flagged"])
    good_speech = [(k, v) for k, v in items.items() if v["tag"] in ("known", "synthetic") and (v["ref"] or v["tag"] == "known") or v["tag"].endswith(("_long", "_short"))]
    good_speech = [(k, v) for k, v in good_speech if not ad.is_collapse(v) and v.get("ref")] + [(k, v) for k, v in ps.items()]
    fp = sum(1 for k, v in good_speech if ad.simulate(v, **kw)["flagged"])
    nonspeech = [(k, v) for k, v in items.items() if v["tag"] == "synthetic" and not v["ref"]]
    fp2 = sum(1 for k, v in nonspeech if ad.simulate(v, **kw)["flagged"])
    print(f"  gate={gate}: TP={tp}/2 FP_speech={fp}/{len(good_speech)} FP_nonspeech={fp2}/{len(nonspeech)}")

# Wilson CI for collapse rates
def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(max(0, c - h), 4), round(min(1, c + h), 4)
print("Wilson CI out-of-set long 1/40:", wilson(1, 40), "combined long+known 2/47:", wilson(2, 47), "clean long 1/20:", wilson(1, 20))

# combined fallback overhead over all tested audio (long40+known7+sample30+short16+synthspeech2)
fb = json.load(open(HD / "fallback_results.json", encoding="utf-8"))["groups"]
tot_audio = sum(g["audio_s"] for g in fb.values()); tot_extra = sum(g["fallback_extra_s"] for g in fb.values()); tot_stream = sum(g["stream_total_s"] for g in fb.values())
tot_n = sum(g["n"] for g in fb.values()); tot_flag = sum(g["n_flagged"] for g in fb.values())
print(f"combined: n={tot_n} audio={tot_audio:.1f}s flagged={tot_flag} ({tot_flag/tot_n*100:.1f}%) extra={tot_extra:.2f}s ({tot_extra/tot_audio:.4f} RTF over all audio, {100*tot_extra/tot_stream:.2f}% of stream compute)")
