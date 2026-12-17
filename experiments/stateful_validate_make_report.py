"""Generate REPORT.md + summary.json from the stateful_validate JSONs."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SV = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode" / "stateful_validate"
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def load(name, default=None):
    p = SV / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return default


def pct(x, nd=2):
    if x is None:
        return "—"
    return f"{100 * x:.{nd}f}"


def fnum(x, nd=3):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def main():
    t1 = load("task1_tv_monsoon.json", {})
    t1l = load("task1_libri180.json", {})
    t2 = load("task2_causal_norm.json", {})
    t3 = load("task3_latency.json", {})
    sweep = json.loads((Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp/opencode/combined_stream/eval_sweep_q16.json").read_text(encoding="utf-8"))
    mask_exp = json.loads((REPO / "results/causal_mask_experiment.json").read_text(encoding="utf-8"))
    direct180 = json.loads((REPO / "results/libri_bench_direct.json").read_text(encoding="utf-8"))
    wave7 = json.loads((REPO / "results/libri_bench_session_wave7.json").read_text(encoding="utf-8"))
    wave6 = json.loads((REPO / "results/libri_bench_session.json").read_text(encoding="utf-8"))

    L = []
    A = L.append
    A("# State-cached streaming Parakeet encoder — cross-dataset validation, causal normalization, latency")
    A("")
    A(f"Generated {time.strftime('%Y-%m-%d %H:%M')} from temp scripts/JSONs in `{SV}` (no repo edits; combined "
      "`lookahead_q=16` graph built in memory bytes, never written to disk; one encoder ORT session at a time; "
      "shared `heavy_eval.lock` held around every model load/eval with heartbeat; threads=2, arena on; "
      "`frost.wer` marks-kept normalizer; incremental greedy TDT).")
    A("")
    A("Configs: **U24** = Q=16, L=32, chunk_full mask, lookahead A=24 frames (1.92 s), lookahead keys visible; "
      "**U16** = same with A=16 frames (1.28 s). Mel frontend: `sherpa_logmel(128, normalize='none')` + "
      "whole-utterance per-feature population norm (`combined_lib.mel_frontend`), identical to the prior "
      "combined_stream sweep unless stated.")
    A("")

    # ---------------- 1. cross-dataset ----------------
    A("## 1. Cross-dataset WER/CER + RTF")
    A("")
    A("### 1a. TV (`testing_video_english_16k.wav`, 43.37 s, 164 ref words; reference = `results/parakeet06b_v2_local.json:testing_video_text`)")
    A("")
    A("| System | WER % | CER % | enc/decode RTF | chunk ms mean / p95 | note |")
    A("|---|---|---|---|---|---|")
    if t1:
        sb = t1["sherpa_baseline"]["sets"]["tv"]["summary"]
        A(f"| Sherpa direct whole-file baseline (rerun, same env) | {pct(sb['wer'])} | {pct(sb['cer'])} | {fnum(sb['rtf'])} | — | OfflineRecognizer, 7.82 s decode; committed ref 0.00/0.00 |")
        wb = t1["whole_manual_baseline"]["summary"]["tv"]
        A(f"| Matched manual harness whole single-shot (combined graph one-shot) | {pct(wb['wer'])} | {pct(wb['cer'])} | {fnum(wb['enc_rtf'])} | — | full-utt pop norm + batch TDT; 2 word edits vs ref |")
        mr = mask_exp["tv_monsoon6_sweep"]["L-1_R16"]
        A(f"| Masked R16 reference (committed, `results/causal_mask_experiment.json`) | {pct(mr['tv_wer_vs_06b_offline'])} | {pct(mr['tv_cer_vs_06b_offline'])} | {fnum(mr['tv_dt_s']/43.37)} | — | sherpa direct on masked encoder; not rerun |")
        for key in ("U24", "U16"):
            if key in t1["configs"]:
                sm = t1["configs"][key]["sets"]["tv"]["summary"]
                A(f"| **{key}** stateful streaming (lookahead {24 if key=='U24' else 16}) | {pct(sm['wer'])} | {pct(sm['cer'])} | {fnum(sm['enc_rtf'])} | {sm['chunk_s_mean_ms']:.1f} / {sm['chunk_s_p95_ms']:.1f} | {sm['n_chunks']} chunks, enc {sm['enc_s']:.2f} s, e2e RTF {sm['end2end_rtf']:.3f} |")
    A("")
    A("TV hypotheses (differences vs ref):")
    if t1:
        for key in ("U24", "U16"):
            if key in t1["configs"]:
                u = t1["configs"][key]["sets"]["tv"]["utts"][0]
                A(f"- **{key}** (WER {pct(t1['configs'][key]['sets']['tv']['summary']['wer'])}): {u['hyp']}")
        u = t1["whole_manual_baseline"]["sets"]["tv"][0]
        A(f"- **manual whole** ({pct(t1['whole_manual_baseline']['summary']['tv']['wer'])}): {u['hyp']}")
    A("")
    A("### 1b. Monsoon6 (first 6 sorted wavs in `%LOCALAPPDATA%\\Temp\\opencode\\monsoon`, 36.84 s, 6 utts)")
    A("")
    A("| System | WER % | CER % | enc RTF | chunk ms mean / p95 | note |")
    A("|---|---|---|---|---|---|")
    if t1:
        sb = t1["sherpa_baseline"]["sets"]["monsoon6"]["summary"]
        A(f"| Sherpa direct whole-file baseline (rerun) | {pct(sb['wer'])} | {pct(sb['cer'])} | {fnum(sb['rtf'])} | — | committed base JSON 6.38 / 2.23 |")
        wb = t1["whole_manual_baseline"]["summary"]["monsoon6"]
        A(f"| Matched manual harness whole single-shot | {pct(wb['wer'])} | {pct(wb['cer'])} | {fnum(wb['enc_rtf'])} | — | — |")
        mr = mask_exp["tv_monsoon6_sweep"]["L-1_R16"]
        A(f"| Masked R16 reference (committed) | {pct(mr['monsoon6_wer'])} | {pct(mr['monsoon6_cer'])} | — | — | sherpa direct on masked encoder; not rerun |")
        for key in ("U24", "U16"):
            if key in t1["configs"]:
                sm = t1["configs"][key]["sets"]["monsoon6"]["summary"]
                A(f"| **{key}** stateful streaming | {pct(sm['wer'])} | {pct(sm['cer'])} | {fnum(sm['enc_rtf'])} | {sm['chunk_s_mean_ms']:.1f} / {sm['chunk_s_p95_ms']:.1f} | {sm['n_chunks']} chunks, e2e RTF {sm['end2end_rtf']:.3f} |")
    A("")
    A("### 1c. LibriSpeech 180-clip benchmark subset (test-clean 120 stride 21 + test-other 60 stride 48; audio 836.8 s / 372.9 s)")
    A("")
    A("Same 180-clip subset as the committed 180-clip benchmarks (`bench_libri.py` stride sampling; our loader's audio_s "
      "836.8/372.9 s matches `results/libri_bench_direct.json`). **Note:** this is NOT the 60+30 (stride 43/97) 90-clip subset "
      "used in the lookahead sweep — only 3 clean clips overlap, so numbers below are not directly comparable to the 90-clip table.")
    A("")
    A("| System | WER % clean / other | CER % clean / other | RTF clean / other | chunk ms mean / p95 (clean / other) | source |")
    A("|---|---|---|---|---|---|")
    dc, do = direct180["sets"]["test-clean"], direct180["sets"]["test-other"]
    A(f"| Sherpa direct whole-file (baseline, n=120/60) | {pct(dc['wer'])} / {pct(do['wer'])} | {pct(dc['cer'])} / {pct(do['cer'])} | {fnum(dc['rtf'])} / {fnum(do['rtf'])} | — | committed `results/libri_bench_direct.json` |")
    wc, wo = wave7["sets"]["test-clean"], wave7["sets"]["test-other"]
    A(f"| Shipped Frost session, wave7 (same 180 subset) | {pct(wc['wer'])} / {pct(wo['wer'])} | {pct(wc['cer'])} / {pct(wo['cer'])} | wall {fnum(wc['rtf_wall'])} / {fnum(wo['rtf_wall'])} | — | committed `results/libri_bench_session_wave7.json` (VAD-gated engine, 5120-sample pushes) |")
    w6c, w6o = wave6["sets"]["test-clean"], wave6["sets"]["test-other"]
    A(f"| Shipped Frost session, previous wave (context) | {pct(w6c['wer'])} / {pct(w6o['wer'])} | {pct(w6c['cer'])} / {pct(w6o['cer'])} | wall {fnum(w6c['rtf_wall'])} / {fnum(w6o['rtf_wall'])} | — | committed `results/libri_bench_session.json` |")
    if t1l and "configs" in t1l:
        for key in ("U24", "U16"):
            if key in t1l["configs"]:
                c = t1l["configs"][key]["sets"]["test-clean"]["summary"]
                o = t1l["configs"][key]["sets"]["test-other"]["summary"]
                A(f"| **{key}** stateful streaming (whole-utt pop norm, incremental TDT) | {pct(c['wer'])} / {pct(o['wer'])} | {pct(c['cer'])} / {pct(o['cer'])} | enc {fnum(c['enc_rtf'])} / {fnum(o['enc_rtf'])}; e2e {fnum(c['end2end_rtf'])} / {fnum(o['end2end_rtf'])} | {c['chunk_s_mean_ms']:.1f}/{c['chunk_s_p95_ms']:.1f} / {o['chunk_s_mean_ms']:.1f}/{o['chunk_s_p95_ms']:.1f} | this work (`task1_libri180.json`) |")
    A("")
    A("Context — prior 90-clip subset (test-clean 60 + test-other 30, stride 43/97; different clips) with the identical harness/configs "
      "(committed `eval_sweep_q16.json`):")
    A("")
    A("| System (90-clip subset) | WER clean / other | CER clean / other | enc RTF clean / other |")
    A("|---|---|---|---|")
    c = sweep["configs"]["U24"]["sets"]["test-clean"]["summary"]
    o = sweep["configs"]["U24"]["sets"]["test-other"]["summary"]
    A(f"| U24 committed sweep | {pct(c['wer'])} / {pct(o['wer'])} | {pct(c['cer'])} / {pct(o['cer'])} | {fnum(c['enc_rtf'])} / {fnum(o['enc_rtf'])} |")
    c = sweep["configs"]["U16"]["sets"]["test-clean"]["summary"]
    o = sweep["configs"]["U16"]["sets"]["test-other"]["summary"]
    A(f"| U16 committed sweep | {pct(c['wer'])} / {pct(o['wer'])} | {pct(c['cer'])} / {pct(o['cer'])} | {fnum(c['enc_rtf'])} / {fnum(o['enc_rtf'])} |")
    A("")
    diag = load("diag_trunc.json", {})
    if t1l and "configs" in t1l:
        from frost.wer import normalize, _edit_distance
        A("#### Long-utterance failures on the 180-clip set (truncation / span loss)")
        A("")
        A("| Config | Set | utt idx | dur s | chunks | ref words | hyp words | word edits | utt WER % | effect on set WER |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        fail_summary = {}
        for key in ("U24", "U16"):
            if key not in t1l["configs"]:
                continue
            for sname in ("test-clean", "test-other"):
                utts = t1l["configs"][key]["sets"][sname]["utts"]
                refw = sum(len(normalize(u["ref"]).split()) for u in utts)
                rows_f = []
                for u in utts:
                    rw = len(normalize(u["ref"]).split())
                    hw = len(normalize(u["hyp"]).split())
                    e = _edit_distance(normalize(u["ref"]).split(), normalize(u["hyp"]).split())
                    if hw <= 0.5 * rw and e >= 5:
                        rows_f.append((u, rw, hw, e))
                        A(f"| {key} | {sname} | {u['idx']} | {u['dur_s']:.2f} | {u['n_chunks']} | {rw} | {hw} | {e} | {100*e/rw:.1f} | +{100*e/refw:.2f} pp |")
                if rows_f:
                    tot_e = sum(_edit_distance(normalize(u["ref"]).split(), normalize(u["hyp"]).split()) for u in utts)
                    fe = sum(x[3] for x in rows_f)
                    fr = sum(x[1] for x in rows_f)
                    fail_summary[f"{key}/{sname}"] = {
                        "n_truncated": len(rows_f), "edits_in_truncated": fe, "ref_words_total": refw,
                        "wer_without_truncated": round((tot_e - fe) / (refw - fr), 4)}
                    A(f"| **{key} {sname} summary** | | | | | | | {fe} | | set WER {pct(tot_e/refw)} → **{pct((tot_e-fe)/(refw-fr))}** excluding {len(rows_f)} truncated utt(s) |")
        A("")
        # duration-bucket breakdown (clean+other combined)
        A("Error rate by clip duration (180-clip set, clean+other combined):")
        A("")
        A("| Duration bucket | n utts | ref words | U24 WER % / CER % | U16 WER % / CER % |")
        A("|---|---|---|---|---|")
        buckets = [("< 5 s", 0, 5), ("5–10 s", 5, 10), ("10–15 s", 10, 15), ("≥ 15 s", 15, 1e9)]
        from frost.wer import corpus_wer as _cw, corpus_cer as _cc
        for bname, lo, hi in buckets:
            line = f"| {bname}"
            n_u = 0
            rw = 0
            cells = []
            for key in ("U24", "U16"):
                if key not in t1l.get("configs", {}):
                    cells.append("—")
                    continue
                sel = []
                for sname in ("test-clean", "test-other"):
                    for u in t1l["configs"][key]["sets"][sname]["utts"]:
                        if lo <= u["dur_s"] < hi:
                            sel.append(u)
                if key == "U24":
                    n_u = len(sel)
                    rw = sum(len(normalize(u["ref"]).split()) for u in sel)
                cells.append(f"{pct(_cw([u['ref'] for u in sel], [u['hyp'] for u in sel]))} / {pct(_cc([u['ref'] for u in sel], [u['hyp'] for u in sel]))}")
            A(f"| {bname} | {n_u} | {rw} | {cells[0]} | {cells[1]} |")
        A("")
        if diag:
            n_ok = sum(1 for k, v in diag.items() if k != "note" and v.get("parity"))
            n_all = sum(1 for k in diag if k != "note")
            A(f"Diagnosis (`diag_trunc.json`, {n_all} config×utt cases: clean idx 1008, 1533, 1701, 567, 1029): incremental greedy TDT == batch greedy TDT on the same streamed "
              f"encoder frames in **{n_ok}/{n_all}** cases (parity True), while the matched manual **whole single-shot** encoder+TDT recovers the full transcript on those clips "
              "(e.g. U24 idx 1008: streaming emits 0 tokens in chunks 4–11 → 23 tokens vs whole 43+ words; U16 idx 1533: streaming emits 5 tokens total vs whole full sentence). "
              "So the truncation is a streaming-encoder failure (long blank run / duration jumps driven by chunk-boundary errors), not an incremental-decoder bug. "
              "Note Libri refs spell numbers (e.g. 'EIGHTEEN THIRTY SEVEN') while the model outputs digits ('1837'), which inflates CER more than WER.")
            A("")

    # ---------------- 2. causal norm ----------------
    A("## 2. Causal normalization test (LibriSpeech 60+30, TV, Monsoon6)")
    A("")
    A("Raw log-mel (`sherpa_logmel(128, normalize='none')`) is computed from raw audio; per-feature normalization is then "
      "applied chunk-by-chunk (chunk = 128 mel frames = 1.28 s at Q=16; tail = remainder) by the selected normalizer, "
      "and the SAME U24/U16 stateful streamer consumes the resulting mel. `whole` is the non-causal reference "
      "(whole-utterance per-feature mean/std). "
      "Modes: `cum` = Welford running stats over blocks seen so far, each block normalized with stats up to and including that block "
      "(block 0 uses its own stats); `cum_floor` = cum with std floored at 0.05; `cum_prior` = cum starting from the calibration "
      "stats as 128 pseudo-frames; `fixed_calib` = fixed per-feature mean/std constants from 30 held-out clean Libri clips; "
      "`fixed_tv` = fixed constants from TV audio; `fixed_first` = stats of the first 1.28 s block frozen; "
      "`ema` = EMA (alpha=0.25 per block) of per-block mean/var. U24 was run on Libri with `whole, cum, cum_prior, fixed_calib, fixed_first, ema` "
      "(cum_floor/fixed_tv were only run on TV/Monsoon6 for U24); U16 was run with all 8 modes. TV is 164 words (1 word = 0.61 pp), Monsoon6 94 words "
      "(1 word ≈ 1.06 pp), Libri 60+30 1748 words (1 word ≈ 0.06 pp).")
    A("")
    modes_order = ["whole", "cum", "cum_floor", "cum_prior", "fixed_calib", "fixed_tv", "fixed_first", "ema"]
    if t2 and "configs" in t2:
        for key in ("U24", "U16"):
            if key not in t2["configs"]:
                continue
            ck = t2["configs"][key]
            if "libri" in ck:
                A(f"### 2{('a' if key=='U24' else 'b')}. {key} — LibriSpeech 60+30 ({'primary' if key=='U24' else 'secondary'})")
                A("")
                A("| Normalizer mode | WER % clean / other | CER % clean / other | ΔWER clean / other (pp vs whole) | ΔCER clean / other (pp) | enc RTF clean / other |")
                A("|---|---|---|---|---|---|")
                ref = ck["libri"].get("whole")
                for mode in modes_order:
                    if mode not in ck["libri"]:
                        continue
                    r = ck["libri"][mode]
                    c = r["sets"]["test-clean"]["summary"]
                    o = r["sets"]["test-other"]["summary"]
                    if ref is not None:
                        dcl = (c["wer"] - ref["sets"]["test-clean"]["summary"]["wer"]) * 100
                        dco = (o["wer"] - ref["sets"]["test-other"]["summary"]["wer"]) * 100
                        dcel = (c["cer"] - ref["sets"]["test-clean"]["summary"]["cer"]) * 100
                        dceo = (o["cer"] - ref["sets"]["test-other"]["summary"]["cer"]) * 100
                        delta = f"{dcl:+.2f} / {dco:+.2f}"
                        deltac = f"{dcel:+.2f} / {dceo:+.2f}"
                    else:
                        delta = deltac = "—"
                    star = " (reference)" if mode == "whole" else ""
                    A(f"| {mode}{star} | {pct(c['wer'])} / {pct(o['wer'])} | {pct(c['cer'])} / {pct(o['cer'])} | {delta} | {deltac} | {fnum(c['enc_rtf'])} / {fnum(o['enc_rtf'])} |")
                A("")
                ref = ck["libri"].get("whole")
                if ref is not None:
                    comm_c = sweep["configs"][key]["sets"]["test-clean"]["summary"]
                    comm_o = sweep["configs"][key]["sets"]["test-other"]["summary"]
                    rc = ref["sets"]["test-clean"]["summary"]
                    ro = ref["sets"]["test-other"]["summary"]
                    A(f"Sanity check: in-harness `whole` {key} = {pct(rc['wer'])}/{pct(ro['wer'])} WER, {pct(rc['cer'])}/{pct(ro['cer'])} CER vs committed "
                      f"`eval_sweep_q16.json` {pct(comm_c['wer'])}/{pct(comm_o['wer'])} WER, {pct(comm_c['cer'])}/{pct(comm_o['cer'])} CER.")
                    A("")
            if "tvmonsoon" in ck:
                A(f"### {key} — TV and Monsoon6 quick check")
                A("")
                A("| Normalizer mode | TV WER / CER % | TV ΔWER pp | TV hyp == whole hyp? | Monsoon6 WER / CER % | Mons ΔWER pp |")
                A("|---|---|---|---|---|---|")
                ref_t = ck["tvmonsoon"].get("whole")
                for mode in modes_order:
                    if mode not in ck["tvmonsoon"]:
                        continue
                    r = ck["tvmonsoon"][mode]
                    tv = r["sets"]["tv"]["summary"]
                    mo = r["sets"]["monsoon6"]["summary"]
                    if ref_t is not None:
                        rt = ref_t["sets"]["tv"]["summary"]
                        rm = ref_t["sets"]["monsoon6"]["summary"]
                        dt = (tv["wer"] - rt["wer"]) * 100
                        dm = (mo["wer"] - rm["wer"]) * 100
                        same = (r["sets"]["tv"]["utts"][0]["hyp"] == ref_t["sets"]["tv"]["utts"][0]["hyp"]) if mode != "whole" else True
                        same_s = "yes" if same else "NO"
                    else:
                        dt = dm = 0.0
                        same_s = "—"
                    star = " (reference)" if mode == "whole" else ""
                    A(f"| {mode}{star} | {pct(tv['wer'])} / {pct(tv['cer'])} | {dt:+.2f} | {same_s} | {pct(mo['wer'])} / {pct(mo['cer'])} | {dm:+.2f} |")
                A("")
    else:
        A("_task2 results not yet available._")
        A("")

    # ---------------- 3. latency ----------------
    A("## 3. Streaming latency (real-time pacing simulation)")
    A("")
    A("Timed runner = copy of `combined_lib.CombinedStreamer.run_lookahead` with wall-clock + per-token trace capture "
      "(verified identical transcript to the original on first Libri utt and TV). Arrival model: audio arrives in bursts "
      "every 1.28 s (128 mel frames), burst k at wall t=1.28·k; call j needs audio through `window_end_mel` and becomes "
      "ready at 1.28·ceil(window_end_mel/128); processing is sequential: finish = max(ready, prev_finish) + measured "
      "chunk wall time. Token frame t covers audio [0.08·t, 0.08·(t+1)]. "
      "Lag definitions: `window` = window_end_audio_time − frame_end (intrinsic lookahead only); "
      "`burst wall` = finish_wall − frame_end (includes arrival-grid quantization + processing); "
      "`burst avail` = audio time available at emission (burst grid) − frame_end; `cont` = continuous-1× arrival finish − frame_end.")
    A("")
    if t3 and "configs" in t3:
        for key in ("U24", "U16"):
            if key not in t3["configs"]:
                continue
            ck = t3["configs"][key]
            A(f"### {key} latency")
            A("")
            A("| Utterance | dur s | chunks | enc ms mean / p95 | e2e RTF | token lag window p50 / p95 (s) | token lag burst-wall p50 / p95 (s) | token lag burst-avail p50 / p95 (s) | continuous-wall p50 / p95 (s) | max backlog s | first-token wall s burst / continuous |")
            A("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in ck["runs"]:
                ft = r["first_token"]
                fts = f"{ft['first_token_latency_burst_s']:.2f} / {ft['first_token_latency_cont_s']:.2f}" if ft else "—"
                A(f"| {r['name']} | {r['dur_s']:.2f} | {r['n_chunks']} | {r['enc_ms']['mean']:.1f} / {r['enc_ms']['p95']:.1f} | {r['end2end_rtf']:.3f} | "
                  f"{r['token_lag_window_s']['p50']:.2f} / {r['token_lag_window_s']['p95']:.2f} | "
                  f"{r['token_lag_burst_s']['p50']:.2f} / {r['token_lag_burst_s']['p95']:.2f} | "
                  f"{r['token_lag_avail_s']['p50']:.2f} / {r['token_lag_avail_s']['p95']:.2f} | "
                  f"{r['token_lag_cont_s']['p50']:.2f} / {r['token_lag_cont_s']['p95']:.2f} | {r['max_backlog_s']:.2f} | {fts} |")
            if "libri_agg" in ck:
                a = ck["libri_agg"]
                A(f"| **Libri selected agg ({a['n_utts']} utts)** | {a['audio_s']:.2f} | {a['n_chunks']} | {a['enc_ms']['mean']:.1f} / {a['enc_ms']['p95']:.1f} | {a['e2e_rtf']:.3f} | "
                  f"{a['token_lag_window_s']['p50']:.2f} / {a['token_lag_window_s']['p95']:.2f} | "
                  f"{a['token_lag_burst_s']['p50']:.2f} / {a['token_lag_burst_s']['p95']:.2f} | "
                  f"{a['token_lag_avail_s']['p50']:.2f} / {a['token_lag_avail_s']['p95']:.2f} | "
                  f"{a['token_lag_cont_s']['p50']:.2f} / {a['token_lag_cont_s']['p95']:.2f} | — | — |")
            A("")
            # explicit first-token latency bullets for TV segment/full + Libri
            seg = next((r for r in ck["runs"] if r["set"] == "tv_segment"), None)
            tvr = next((r for r in ck["runs"] if r["set"] == "tv"), None)
            if seg and seg.get("first_token"):
                A(f"- **{key} first-token latency (mid-utterance TV segment {t3['tv_segment']['start_s']:.0f}–{t3['tv_segment']['end_s']:.0f} s, fresh stream)**: "
                  f"{seg['first_token']['first_token_latency_burst_s']:.2f} s on the 1.28 s burst grid "
                  f"({seg['first_token']['first_token_latency_window_s']:.2f} s lookahead window + {seg['first_token']['first_token_latency_burst_s'] - seg['first_token']['first_token_latency_window_s']:.2f} s grid/processing) "
                  f"/ {seg['first_token']['first_token_latency_cont_s']:.2f} s under continuous arrival; first token piece {seg['first_token']['piece']!r}.")
            if tvr and tvr.get("first_token"):
                A(f"- **{key} full TV**: first token emitted at {tvr['first_token']['first_token_latency_burst_s']:.2f} s burst / "
                  f"{tvr['first_token']['first_token_latency_cont_s']:.2f} s continuous; TV chunk enc ms mean/p95 {tvr['enc_ms']['mean']:.1f}/{tvr['enc_ms']['p95']:.1f}, e2e RTF {tvr['end2end_rtf']:.3f} "
                  f"(long 543-frame sequence: attention scores span full T_total).")
            A("- Token lag arithmetic: U24 lookahead window ends 1.92 s past the last emitted core frame (window lag 1.92–3.12 s across the 16 frames of a chunk); "
              "the 1.28 s burst grid adds up to 0.64 s for U24 (3.2 s initial window → ready at 3.84 s) while U16's 2.56 s window lands exactly on a burst boundary, "
              "so U16 `burst-avail` equals `window`; `burst-wall` further adds measured chunk wall time incl. decoder (enc ~0.19–0.30 s/chunk, dec ~0.006 s/chunk). "
              "The sequential runner never accumulates backlog (max backlog < one burst interval), so e2e RTF ≈ enc+dec RTF and lag is dominated by algorithmic lookahead, not compute.")
            A("")
    else:
        A("_task3 results not yet available._")
        A("")

    # ---------------- 4. verdict + caveats ----------------
    A("## 4. Verdict & caveats")
    A("")
    if t2 and "configs" in t2:
        A("### Causal normalization verdict")
        A("")
        for key in ("U24", "U16"):
            ck = t2.get("configs", {}).get(key, {})
            lib = ck.get("libri", {})
            if "whole" in lib and "cum" in lib:
                rc = lib["whole"]["sets"]["test-clean"]["summary"]; ro = lib["whole"]["sets"]["test-other"]["summary"]
                cc = lib["cum"]["sets"]["test-clean"]["summary"]; co = lib["cum"]["sets"]["test-other"]["summary"]
                A(f"- **{key} Libri 60+30, cumulative Welford (`cum`)**: WER {pct(cc['wer'])}/{pct(co['wer'])} vs whole {pct(rc['wer'])}/{pct(ro['wer'])} "
                  f"(Δ {(cc['wer']-rc['wer'])*100:+.2f}/{(co['wer']-ro['wer'])*100:+.2f} pp clean/other); "
                  f"CER {pct(cc['cer'])}/{pct(co['cer'])} vs {pct(rc['cer'])}/{pct(ro['cer'])} "
                  f"(Δ {(cc['cer']-rc['cer'])*100:+.2f}/{(co['cer']-ro['cer'])*100:+.2f} pp).")
                # per-utt movement cum vs whole
                from frost.wer import normalize as _n, _edit_distance as _ed
                mv = []
                for sname in ("test-clean", "test-other"):
                    wu = {u["idx"]: u for u in lib["whole"]["sets"][sname]["utts"]}
                    cu = {u["idx"]: u for u in lib["cum"]["sets"][sname]["utts"]}
                    n_ch = sum(1 for i in wu if wu[i]["hyp"] != cu[i]["hyp"])
                    net = sum(_ed(_n(cu[i]["ref"]).split(), _n(cu[i]["hyp"]).split()) - _ed(_n(wu[i]["ref"]).split(), _n(wu[i]["hyp"]).split()) for i in wu)
                    mv.append(f"{sname}: {n_ch}/{len(wu)} hyps changed, net {net:+d} word edits")
                A(f"  Per-utterance movement (`cum` vs `whole`): {'; '.join(mv)} → differences are scattered per-clip noise, not a systematic shift.")
            tv = ck.get("tvmonsoon", {})
            if "whole" in tv and "cum" in tv:
                wt = tv["whole"]["sets"]["tv"]["summary"]; wm = tv["whole"]["sets"]["monsoon6"]["summary"]
                ct = tv["cum"]["sets"]["tv"]["summary"]; cm = tv["cum"]["sets"]["monsoon6"]["summary"]
                A(f"- **{key} TV / Monsoon6, `cum`**: TV {pct(ct['wer'])}/{pct(ct['cer'])} vs whole {pct(wt['wer'])}/{pct(wt['cer'])} "
                  f"(Δ {(ct['wer']-wt['wer'])*100:+.2f} pp WER); Monsoon6 {pct(cm['wer'])}/{pct(cm['cer'])} vs whole {pct(wm['wer'])}/{pct(wm['cer'])} "
                  f"(Δ {(cm['wer']-wm['wer'])*100:+.2f} pp WER).")
        A("- **TV/Monsoon6 movement under `cum`**: U24 TV 6→8 word edits (drops the phrase 'the lag.'; 1 word = 0.61 pp); U16 TV 10→11 edits ('700'→'70'); "
          "U16 Monsoon6 improves 7.45→6.38% (same 1 word edit). `cum_floor` (std floor 0.05) gives identical WER/CER to `cum` on TV/Monsoon6 for both configs. "
          "`cum_prior`, `fixed_first` and `ema` move TV/Monsoon by 0–3 word edits; `fixed_first` and `fixed_calib` degrade TV the most among adaptive/plausible options.")
        A("- **Verdict:** cumulative running (Welford) normalization over 1.28 s chunks — computed causally with stats up to and including the "
          "current chunk — is essentially free on U24 (0.00/0.00 pp WER; CER ±0.05 pp) and costs at most +0.35 pp clean WER / +0.55 pp clean CER "
          "on U16 (0.00 pp on other), with small mixed changes on TV/Monsoon6 consistent with a few word edits (TV 1 word = 0.61 pp). "
          "Fixed global per-feature constants are NOT safe across domains: clean-Libri-calibrated `fixed_calib` costs +0.98 pp (U24) / +1.82 pp "
          "(U16) other-set WER on Libri and +8.5 / +6.7 pp TV WER (U24/U16); TV-calibrated `fixed_tv` is identical to whole on TV but catastrophic on Monsoon6 "
          "(39.4% / 34.0% WER). Per-utt first-block stats (`fixed_first`) and EMA are better than cross-domain fixed constants but still slightly "
          "worse than cumulative Welford on Libri (+0.1–0.3 pp). The calibration prior variant (`cum_prior`) helps clean on U24 but hurts other "
          "(+0.65 pp) and is mixed on U16 (+0.33 pp other). Recommendation: use plain cumulative Welford (with an optional tiny std floor "
          "for silence-heavy audio, e.g. `cum_floor` 0.05 which was identical to `cum` on these sets) instead of whole-utterance normalization.")
        A("")
    A("### Caveats")
    A("")
    A("- **Sample noise (small n).** TV is one 43.4 s file with 164 reference words → 1 word edit = 0.61 pp WER; Monsoon6 is 6 clips / 36.8 s / 94 ref words "
      "(1 word ≈ 1.06 pp); Libri 60+30 is 90 clips (1748 ref words) and its stride-43/97 subset differs from the 180-clip stride-21/48 subset "
      "(3372 ref words; only 3 clean clips overlap). Do not compare 90-clip and 180-clip numbers directly.")
    A("- **Long-utterance streaming failures on 180 clips.** On the 180-clip set U24 clean WER is inflated by one truncated clip "
      "(idx 1008, 15.1 s; +1.34 pp of the 3.80%); U16 clean suffers idx 1533/1701 truncations plus span loss on idx 567/1029; other set has no hard truncations. "
      "Incremental == batch TDT on the same streamed frames, and whole single-shot recovers the full transcript, so this is a streaming-encoder/TDT blank-run failure "
      "at chunk boundaries, not an incremental-decoder bug. It was not visible at this severity on the 90-clip subset (which has no such long clips) — "
      "this is the main honesty caveat for U24/U16 accuracy parity.")
    A("- **Harness differences.** Direct baselines use sherpa `OfflineRecognizer` whole-file (internal knf frontend/TDT); our streaming runs use manual "
      "`sherpa_logmel(128)` + numpy population norm + greedy TDT (`IncrementalTDT`). Matched manual whole single-shot differs slightly from sherpa "
      "(TV 1.22% vs 0.0%; Monsoon6 CER 2.43 vs 2.23; Libri 60+30 prior 2.54/2.31 vs 2.45/2.80). Shipped session wave7 numbers (3.28/4.73) come from the "
      "Frost VAD-gated engine fed 5120-sample pushes with commit policy and wall RTF covering the whole engine — a different pipeline from raw encoder chunking; "
      "they are quoted from `results/libri_bench_session_wave7.json`, not rerun. Masked R16 references are quoted from `results/causal_mask_experiment.json` "
      "(sherpa direct on the masked encoder), not rerun (would need a 600 MB on-disk model, skipped under disk constraint).")
    A("- **Non-causal reference.** All Task-1 numbers (and the `whole` column of Task 2) use whole-utterance per-feature mean/std, which is two-pass "
      "(uses future audio). Task 2 quantifies the streaming-causal replacement; encoder latency excludes the mel frontend (frontend cost is ~ms per clip, "
      "and normalization itself measured ≤ ~20 ms per utterance in numpy).")
    A("- **Timings noisy / host slower than prior sweep.** Measured enc RTF (U24 ~0.24 on Libri 180, 0.22–0.24 on 60+30; TV 0.32–0.36 across runs) is higher than the "
      "committed sweep (0.213–0.222) and build/session times were 8.6–14.7 s / 3–6.8 s vs 4.0 / 2.8 s earlier, indicating host contention/frequency variation "
      "(TV U24 was 0.361 in task1 during the slowest build, 0.290–0.318 in task2/task3). "
      "Chunk cost grows with utterance length because attention scores are still computed over the full cached T_total (masked keys are not sliced from the KV "
      "tensor), so long TV (543 frames) chunks cost ~400–460 ms (U24) vs ~250–280 ms on short Libri clips.")
    A("- **Causal norm chunking subtlety.** Normalization blocks are 128 raw-mel frames (1.28 s) aligned with core frame chunks; the U24 lookahead window "
      "of a call reads up to 1.5 blocks ahead (A=24 frames = 1.92 s), so lookahead keys use stats through their own 1.28 s block (up to 0.64 s more audio than "
      "the encoder call's actual window); emitted core frames only ever use stats up to their own block. `cum` uses no prior/floor; on Libri 60+30 no first-block "
      "bin std was < 0.05 (min 0.093), on Monsoon6 silent bins reached 0.003 where `cum_floor` (std floor 0.05) guarded against blow-up and gave identical WER.")
    A("- **Lock/disk.** Shared `heavy_eval.lock` (os.makedirs + heartbeat, 15 min stale timeout) was held for every model load/eval and released; "
      "one encoder ORT session at a time; model built as in-memory bytes only — no `.onnx` written to disk; no repository files modified.")
    A("")
    A("## 5. Artifacts (temp dir)")
    A("")
    A("- Scripts: `sv_lib.py`, `run_task1_tv_monsoon.py`, `run_task1_libri180.py`, `run_task2.py`, `run_task3.py`, `diag_trunc.py`, `make_report.py`, `summarize_task2.py`")
    A("- JSONs: `task1_tv_monsoon.json`, `task1_libri180.json`, `task2_causal_norm.json`, `task3_latency.json`, `diag_trunc.json`, `calib_norm.json`, `libri180_indices.json`, `summary.json`")
    A("- Logs: `task1_tv_monsoon.log`, `task1_libri180.log`, `task2_causal_norm.log`, `task3_latency.log`, `diag_trunc.log`")

    (SV / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- compact summary.json ----------------
    def compact_t1(t):
        if not t:
            return None
        o = {"sherpa_baseline": {}, "whole_manual_baseline": {}, "configs": {}}
        for s, v in t.get("sherpa_baseline", {}).get("sets", {}).items():
            o["sherpa_baseline"][s] = v["summary"]
        for s, v in t.get("whole_manual_baseline", {}).get("summary", {}).items():
            o["whole_manual_baseline"][s] = v
        for k, v in t.get("configs", {}).items():
            o["configs"][k] = {s: sv_["summary"] for s, sv_ in v["sets"].items()}
        return o

    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threads": 2, "arena": True,
        "task1_tv_monsoon": compact_t1(t1),
        "task1_libri180": ({k: {s: sv_["summary"] for s, sv_ in v["sets"].items()} | {"eval_s": v.get("eval_s")}
                            for k, v in t1l.get("configs", {}).items()} if t1l else None),
        "task1_libri180_data_audio_s": t1l.get("data_audio_s") if t1l else None,
        "task2_causal_norm": {},
        "task3_latency": {},
        "references_committed": {
            "libri_bench_direct_180": direct180["sets"],
            "libri_bench_session_wave7_180": wave7["sets"],
            "masked_R16_tv_monsoon6": mask_exp["tv_monsoon6_sweep"]["L-1_R16"],
            "masked_R16_libri_60_30": mask_exp["libri_60_30_direct_sweep"]["L-1_R16"],
            "sweep_q16_90clip": {k: {s: sweep["configs"][k]["sets"][s]["summary"] for s in ("test-clean", "test-other")}
                                 for k in ("U24", "U16") if k in sweep.get("configs", {})},
        },
    }
    for key, ck in (t2.get("configs", {}) if t2 else {}).items():
        summary["task2_causal_norm"][key] = {}
        for ds, modes in ck.items():
            summary["task2_causal_norm"][key][ds] = {}
            for mode, r in modes.items():
                if ds == "libri":
                    summary["task2_causal_norm"][key][ds][mode] = {
                        "test-clean": r["sets"]["test-clean"]["summary"], "test-other": r["sets"]["test-other"]["summary"]}
                else:
                    summary["task2_causal_norm"][key][ds][mode] = {
                        "tv": r["sets"]["tv"]["summary"], "monsoon6": r["sets"]["monsoon6"]["summary"],
                        "tv_hyp": r["sets"]["tv"]["utts"][0]["hyp"]}
    for key, ck in (t3.get("configs", {}) if t3 else {}).items():
        summary["task3_latency"][key] = {
            "libri_agg": ck.get("libri_agg"),
            "runs": [{k: r[k] for k in ("name", "set", "idx", "dur_s", "n_chunks", "n_tokens", "enc_ms", "dec_ms", "chunk_wall_ms", "enc_rtf", "end2end_rtf",
                                        "token_lag_window_s", "token_lag_cont_s", "token_lag_burst_s", "token_lag_avail_s", "max_backlog_s", "first_token")}
                     for r in ck["runs"]],
        }
    (SV / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", SV / "REPORT.md", "and", SV / "summary.json")


if __name__ == "__main__":
    main()
