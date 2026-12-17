"""Collapse detector design/evaluation + fallback simulation from saved probe signals.
No ORT needed. Evaluates online rules on probe_long.json (+ probe_sample.json when present):
  R_Z(K): K consecutive speech-active zero-token chunks, after >= min_tokens emitted
  R_B(p,m): single zero-token speech-active chunk with mean blank prob >= p and blank logit margin >= m
  R_R(W,rate): trailing W-chunk tokens/speech-second < rate (speech-active seconds only)
  R_FIN: end-of-utterance trailing-window rate check
Saves detector_results.json + fallback_results.json and prints tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HD = Path(__file__).resolve().parent
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from frost.wer import corpus_wer, corpus_cer, normalize, _edit_distance  # noqa: E402

GATE_MEL = -12.0       # raw log-mel max-bin value above which a chunk is speech-active
MIN_TOKENS_PRIOR = 3   # require some speech tokens emitted before flagging (excludes pure noise/silence)


def is_collapse(rec):
    sw, ww = rec.get("stream_wer"), rec.get("whole_wer")
    return sw is not None and ww is not None and sw > 0.30 and (sw - ww) > 0.25


def collapse_start(rec):
    ct = rec["chunk_tokens"]
    i = len(ct)
    while i > 0 and ct[i - 1] == 0:
        i -= 1
    if i == len(ct):
        # find first zero after last non-zero; fallback: longest zero run
        return None
    return i


def simulate(rec, gate=GATE_MEL, min_tokens=MIN_TOKENS_PRIOR, K=2, use_blank=False, p_thr=0.98, m_thr=5.0,
             W=4, rate_thr=0.3, fin_check=True, Wf=4, fin_rate_thr=0.3):
    rows = rec["rows"]
    run = 0
    flag = None
    reason = None
    for j, r in enumerate(rows):
        tok = r["tokens"]
        speech = (r["raw_mel_max"] is not None and r["raw_mel_max"] > gate)
        cum_after = r["cum_tokens"]
        if tok == 0 and speech:
            run += 1
        else:
            run = 0
        # Rule A: K consecutive speech-active zero-token chunks
        if flag is None and cum_after >= min_tokens and run >= K:
            flag = j; reason = f"zero_run_{K}"
        # Rule B: blank-confidence single-chunk trigger
        if flag is None and use_blank and cum_after >= min_tokens and tok == 0 and speech:
            if (r["p_blank_mean"] or 0) >= p_thr and (r["margin_blank_mean"] or 0) >= m_thr:
                flag = j; reason = f"blank_conf(p>={p_thr},m>={m_thr})"
        # Rule C: trailing window rate
        if flag is None and W and j + 1 >= W and cum_after >= min_tokens:
            win = rows[j + 1 - W:j + 1]
            speech_sec = sum(w["core"] * 0.08 for w in win if (w["raw_mel_max"] is not None and w["raw_mel_max"] > gate))
            tok_w = sum(w["tokens"] for w in win)
            if speech_sec >= 2.0 and tok_w / speech_sec < rate_thr:
                flag = j; reason = f"window_rate_W{W}<{rate_thr}"
    finish_flag = False
    if flag is None and fin_check and len(rows) > 0 and rows[-1]["cum_tokens"] >= min_tokens:
        win = rows[-Wf:]
        speech_sec = sum(w["core"] * 0.08 for w in win if (w["raw_mel_max"] is not None and w["raw_mel_max"] > gate))
        tok_w = sum(w["tokens"] for w in win)
        if speech_sec >= 2.0 and tok_w / speech_sec < fin_rate_thr:
            flag = len(rows) - 1; reason = f"finish_rate_W{Wf}<{fin_rate_thr}"; finish_flag = True
    return {"flagged": flag is not None, "flag_chunk": flag, "reason": reason, "finish_flag": finish_flag}


def main():
    d = json.load(open(HD / "probe_long.json", encoding="utf-8"))
    items = d["items"]
    sample = {}
    ps = HD / "probe_sample.json"
    if ps.exists():
        sample = json.load(open(ps, encoding="utf-8")).get("items", {})

    long_out = [(k, v) for k, v in items.items() if v["tag"].endswith("_long")]
    known = [(k, v) for k, v in items.items() if v["tag"] == "known"]
    short = [(k, v) for k, v in items.items() if v["tag"].endswith("_short")]
    synth = [(k, v) for k, v in items.items() if v["tag"] == "synthetic"]
    synth_speech = [(k, v) for k, v in synth if v["ref"]]
    synth_nonspeech = [(k, v) for k, v in synth if not v["ref"]]
    sample_items = list(sample.items())
    coll = [(k, v) for k, v in long_out + known if is_collapse(v)]
    good_speech = [(k, v) for k, v in long_out + known + short + synth_speech + sample_items if not is_collapse(v)]

    print(f"counts: long_out={len(long_out)} known={len(known)} short={len(short)} synth_speech={len(synth_speech)} "
          f"synth_nonspeech={len(synth_nonspeech)} sample60_30={len(sample_items)} collapses={len(coll)} {[k for k,_ in coll]}")

    # inspect zero-token speech-active chunks in good clips (for blank-conf rule FPR)
    print("\n== zero-token speech-active chunks in good speech clips ==")
    n_zt = 0
    for k, v in good_speech:
        for j, r in enumerate(v["rows"]):
            if r["tokens"] == 0 and r["raw_mel_max"] is not None and r["raw_mel_max"] > GATE_MEL:
                n_zt += 1
                print(f"  {k:36s} ch{j:2d}/{v['n_chunks']:2d} last={j==v['n_chunks']-1} melmax={r['raw_mel_max']:.2f} "
                      f"pblank={r['p_blank_mean']} margin={r['margin_blank_mean']} joins={r['n_joins']} cum={r['cum_tokens']}")
    print(f"  total zero-token speech-active chunks in good speech clips: {n_zt}")

    # collapse start & trailing zero runs
    print("\n== collapsing clips ==")
    coll_info = {}
    for k, v in coll:
        z0 = collapse_start(v)
        coll_info[k] = {"collapse_start_chunk": z0, "chunk_tokens": v["chunk_tokens"], "stream_wer": v["stream_wer"],
                        "whole_wer": v["whole_wer"], "stream_tokens": v["stream_tokens"],
                        "dur_s": v["dur_s"], "n_chunks": v["n_chunks"]}
        print(f"  {k}: dur={v['dur_s']:.2f} chunks={v['n_chunks']} collapse_start_chunk={z0} chunk_tokens={v['chunk_tokens']} sWER={v['stream_wer']} wWER={v['whole_wer']}")

    # evaluate rule grid
    grid = {
        "Z_K2 (recommended?)": dict(K=2, use_blank=False, W=None, fin_check=False),
        "Z_K3": dict(K=3, use_blank=False, W=None, fin_check=False),
        "Z_K4": dict(K=4, use_blank=False, W=None, fin_check=False),
        "B(p.98,m5)": dict(K=999, use_blank=True, p_thr=0.98, m_thr=5.0, W=None, fin_check=False),
        "B(p.95,m3)": dict(K=999, use_blank=True, p_thr=0.95, m_thr=3.0, W=None, fin_check=False),
        "R_W3<0.3": dict(K=999, use_blank=False, W=3, rate_thr=0.3, fin_check=False),
        "R_W4<0.3": dict(K=999, use_blank=False, W=4, rate_thr=0.3, fin_check=False),
        "Z_K2+W4<0.3+fin": dict(K=2, use_blank=False, W=4, rate_thr=0.3, fin_check=True, Wf=4, fin_rate_thr=0.3),
        "Z_K2+W4<0.3+fin (W4=0.2)": dict(K=2, use_blank=False, W=4, rate_thr=0.2, fin_check=True, Wf=4, fin_rate_thr=0.2),
        "Z_K3+B(.98,5)+fin": dict(K=3, use_blank=True, p_thr=0.98, m_thr=5.0, W=4, rate_thr=0.2, fin_check=True, Wf=4, fin_rate_thr=0.2),
        "Z_K2+B(.98,5)+W4<0.2+fin": dict(K=2, use_blank=True, p_thr=0.98, m_thr=5.0, W=4, rate_thr=0.2, fin_check=True, Wf=4, fin_rate_thr=0.2),
    }
    print("\n== detector grid ==")
    results = {"gate_mel": GATE_MEL, "min_tokens_prior": MIN_TOKENS_PRIOR, "collapse_info": coll_info, "collapse_signals": {}, "rules": {}}
    for k, v in coll:
        results["collapse_signals"][k] = [r for r in v["rows"]]
    for rname, kw in grid.items():
        tp = 0
        flags_coll = {}
        lat = []
        for k, v in coll:
            sim = simulate(v, **kw)
            if sim["flagged"]:
                tp += 1
                z0 = coll_info[k]["collapse_start_chunk"]
                l = sim["flag_chunk"] - z0 if z0 is not None else None
                flags_coll[k] = {"flag_chunk": sim["flag_chunk"], "latency_chunks": l, "reason": sim["reason"],
                                 "audio_end_s": v["rows"][sim["flag_chunk"]]["audio_end_s"], "finish_flag": sim["finish_flag"]}
                if l is not None:
                    lat.append(l)
        fp_good = []
        for k, v in good_speech:
            sim = simulate(v, **kw)
            if sim["flagged"]:
                fp_good.append((k, sim))
        fp_syn = []
        for k, v in synth_nonspeech:
            sim = simulate(v, **kw)
            if sim["flagged"]:
                fp_syn.append((k, sim))
        fp_long = [x for x in fp_good if x[0] in dict(long_out)]
        fp_known = [x for x in fp_good if x[0] in dict(known)]
        fp_short = [x for x in fp_good if x[0] in dict(short)]
        fp_samp = [x for x in fp_good if x[0] in sample]
        fp_sp = [x for x in fp_good if x[0] in dict(synth_speech)]
        rec = {"TP": tp, "n_collapse": len(coll), "flags_collapse": flags_coll, "latency_chunks": lat,
               "FP_good_speech": len(fp_good), "FP_long": len(fp_long), "FP_known": len(fp_known), "FP_short": len(fp_short),
               "FP_sample60_30": len(fp_samp), "FP_synth_speech": len(fp_sp), "FP_nonspeech": len(fp_syn),
               "n_good_speech": len(good_speech), "n_nonspeech": len(synth_nonspeech), "fp_details": fp_good[:5] + fp_syn[:3]}
        results["rules"][rname] = rec
        print(f"  {rname:28s} TP={tp}/{len(coll)} lat_chunks={lat} flags={[(k, x['flag_chunk'], x['reason']) for k, x in flags_coll.items()]} "
              f"FP good={len(fp_good)}/{len(good_speech)} (long {len(fp_long)}, known {len(fp_known)}, short {len(fp_short)}, sample30 {len(fp_samp)}, synthSpeech {len(fp_sp)}) nonspeech={len(fp_syn)}/{len(synth_nonspeech)}")
    (HD / "detector_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    # ---------------- fallback simulation ----------------
    def grp_wer(rows, field):
        rr = [v["ref"] for k, v in rows if v.get("ref")]
        hh = [v[field] for k, v in rows if v.get("ref")]
        return round(corpus_wer(rr, hh), 4), round(corpus_cer(rr, hh), 4)

    rule_name = "Z_K2+W4<0.3+fin"
    fb = {"rule": rule_name, "groups": {}}
    for gname, rows in (("long_out_40", long_out), ("known_7", known), ("sample60_30", sample_items),
                        ("short_16", short), ("synth_speech_2", synth_speech)):
        if not rows:
            continue
        flagged = []
        hyps_fb = []
        refs = []
        for k, v in rows:
            sim = simulate(v, **grid[rule_name])
            is_c = sim["flagged"]
            if is_c:
                flagged.append(k)
            hyps_fb.append(v["whole_text"] if is_c else v["stream_text"])
            refs.append(v["ref"])
        w_stream = grp_wer(rows, "stream_text")
        w_whole = grp_wer(rows, "whole_text")
        w_fb = (round(corpus_wer(refs, hyps_fb), 4), round(corpus_cer(refs, hyps_fb), 4)) if any(refs) else (None, None)
        audio_s = sum(v["dur_s"] for k, v in rows)
        fb_audio_s = sum(v["dur_s"] for k, v in rows if k in flagged)
        fb_extra_s = sum(v["whole_enc_s"] + v.get("whole_dec_s", 0.0) for k, v in rows if k in flagged)
        stream_total_s = sum(v["stream_enc_s"] + v.get("stream_dec_s", 0.0) for k, v in rows)
        rec = {"n": len(rows), "audio_s": round(audio_s, 2), "n_flagged": len(flagged), "flagged": flagged,
               "fallback_rate": round(len(flagged) / len(rows), 4), "flagged_audio_frac": round(fb_audio_s / max(audio_s, 1e-9), 4),
               "WER_stream": w_stream[0], "CER_stream": w_stream[1], "WER_whole": w_whole[0], "CER_whole": w_whole[1],
               "WER_fallback": w_fb[0], "CER_fallback": w_fb[1],
               "fallback_extra_s": round(fb_extra_s, 2), "extra_RTF_over_all_audio": round(fb_extra_s / max(audio_s, 1e-9), 4),
               "stream_total_s": round(stream_total_s, 2), "fallback_overhead_pct_of_stream_compute": round(100 * fb_extra_s / max(stream_total_s, 1e-9), 2)}
        fb["groups"][gname] = rec
        print(f"  FB {gname:16s} n={len(rows):2d} flagged={len(flagged)} {flagged} | WER/CER stream {w_stream[0]}/{w_stream[1]} whole {w_whole[0]}/{w_whole[1]} "
              f"fallback {w_fb[0]}/{w_fb[1]} | extra whole s={fb_extra_s:.2f} ({rec['extra_RTF_over_all_audio']:.4f} RTF over all audio; {rec['fallback_overhead_pct_of_stream_compute']:.1f}% of stream compute)")
    # per-collapse recovery table
    fb["per_collapse"] = {}
    for k, v in coll:
        sim = simulate(v, **grid[rule_name])
        z0 = coll_info[k]["collapse_start_chunk"]
        flag_s = v["rows"][sim["flag_chunk"]]["audio_end_s"] if sim["flagged"] else None
        z0_start_s = (v["rows"][z0]["audio_end_s"] - v["rows"][z0]["core"] * 0.08) if z0 is not None else None
        fb["per_collapse"][k] = {"dur_s": v["dur_s"], "stream_tokens": v["stream_tokens"], "stream_wer": v["stream_wer"],
                                 "whole_wer": v["whole_wer"], "detected": sim["flagged"], "flag_chunk": sim["flag_chunk"],
                                 "reason": sim["reason"], "flag_audio_s": flag_s,
                                 "collapse_start_chunk": z0, "collapse_start_audio_s": round(z0_start_s, 3) if z0_start_s is not None else None,
                                 "detect_after_collapse_start_s": round(flag_s - z0_start_s, 3) if (flag_s is not None and z0_start_s is not None) else None,
                                 "fallback_extra_s": round(v["whole_enc_s"] + v.get("whole_dec_s", 0.0), 3),
                                 "whole_text": v["whole_text"], "stream_text": v["stream_text"]}
    fb["alt_configs_on_collapses"] = d.get("alt_configs", {})
    (HD / "fallback_results.json").write_text(json.dumps(fb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote detector_results.json, fallback_results.json")


if __name__ == "__main__":
    main()
