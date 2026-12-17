"""Generate stateful_harden/REPORT.md + summary.json from probe/detector/fallback JSONs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HD = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from frost.wer import corpus_wer, corpus_cer, normalize  # noqa: E402

pl = json.load(open(HD / "probe_long.json", encoding="utf-8"))
ps = json.load(open(HD / "probe_sample.json", encoding="utf-8"))
det = json.load(open(HD / "detector_results.json", encoding="utf-8"))
fb = json.load(open(HD / "fallback_results.json", encoding="utf-8"))
items = pl["items"]
sample_items = ps["items"]


def is_collapse(rec):
    sw, ww = rec.get("stream_wer"), rec.get("whole_wer")
    return sw is not None and ww is not None and sw > 0.30 and (sw - ww) > 0.25


def wc(rows, field):
    rr = [v["ref"] for k, v in rows if v.get("ref")]
    if not rr:
        return None, None
    return corpus_wer(rr, [v[field] for k, v in rows if v.get("ref")]), corpus_cer(rr, [v[field] for k, v in rows if v.get("ref")])


def pct(x):
    return "—" if x is None else f"{100*x:.2f}"


long_all = [(k, v) for k, v in items.items() if v["tag"].endswith("_long")]
clean_long = [(k, v) for k, v in long_all if v["tag"] == "test-clean_long"]
other_long = [(k, v) for k, v in long_all if v["tag"] == "test-other_long"]
known = [(k, v) for k, v in items.items() if v["tag"] == "known"]
short = [(k, v) for k, v in items.items() if v["tag"].endswith("_short")]
synth = [(k, v) for k, v in items.items() if v["tag"] == "synthetic"]
synth_speech = [(k, v) for k, v in synth if v["ref"]]
synth_non = [(k, v) for k, v in synth if not v["ref"]]
sample = list(sample_items.items())
coll = [(k, v) for k, v in long_all + known if is_collapse(v)]

L = []
A = L.append
A("# Hardening rare long-clip greedy-TDT collapses — collapse rate, streaming detector, whole-file fallback")
A("")
A(f"Generated {time.strftime('%Y-%m-%d %H:%M')} — temp-only in `{HD}` (no repo edits; `lookahead_q=16` combined graph built as in-memory bytes; "
  "one encoder ORT session at a time; `heavy_eval.lock` around builds/evals; threads=2, arena on; `frost.wer` marks-kept; "
  "fixed config U24: Q=16, A=24, L=128 chunk_full, KV slice W=128; utterance pop-norm mel harness = prior reports).")
A("")
A("## TL;DR")
A("")
A("- **Collapse rate with fixed U24 on out-of-set long clips (>=9 s, excluding 180-set and 60+30 subsets): 1 / 40 = 2.5%** "
  "(95% Wilson CI 0.4–12.9%; clean 1/20, other 0/20) — `test-clean_long:1790` (13.93 s) collapses: WER 65.6% vs whole 0.0%, "
  "chunk_tokens [7,7,8,8,2,0,0,0,0,0,0]. The prior known out-of-set clip `test-clean row 1455` (21.25 s) also collapses (63.3% vs 2.0%), "
  "giving 2 / 47 = 4.3% including prior-known probes; the 6 other previously failing clips (1008/1533/1701/567/1029/258) are all clean under the fix; "
  "0 collapses in 30 60+30 sample clips, 16 short clips, 2 silence-padded speech clips, and 6 silent/noise clips.")
A("- **Detector (streaming-only, no reference): 2/2 collapses detected (100% TPR), 0/93 false positives on good speech clips, 0/6 on silent/noise clips.** "
  "Recommended rule: speech-active chunk (`raw_mel_max > -12.0` dB log-mel) + **K=2 consecutive zero-token chunks** + `cum_tokens >= 3`; "
  "optional belt: trailing 4-chunk tokens/speech-second < 0.3 at finish. Flags at chunk 6 (audio 8.96 s) for 1790 and chunk 8 (11.52 s) for 1455 — "
  "**2.56 s after the collapse start** (1 chunk after the first zero-token chunk). Blank-confidence alone is NOT a good detector (16/93 good clips have a normal blank final tail chunk with p_blank≈1.0).")
A("- **Fallback = whole-file single-shot encoder on the buffered utterance + batch greedy TDT** (`single_shot_encode` + `batch_tdt`, same session, ~0.10 RTF). "
  "On the 40 out-of-set long clips: WER/CER **4.09/2.13% → 2.81/0.80%** (whole single-shot 2.32/0.53%); flagged 1/40 (2.5%); extra compute 1.52 s "
  "(0.0026 RTF over all audio, 0.9% of streaming compute). On known 7: 13.48/11.99% → **2.25/0.76%** (only 1455 flagged; 2.04 s extra). "
  "On the 30-clip 60+30 sample: 0 flags, WER unchanged 2.95/1.04%; combined over all 95 speech clips tested: 2 flags (2.1%), extra 3.56 s = 0.0036 RTF over all audio (1.24% of stream compute). "
  "Alternative re-stream configs are per-clip inconsistent (A28/L32 rescue 1790 but A32/L64 fail it; A32/L64/L32 rescue 1455, A28 only 14.3%); whole single-shot is faster and recovers both.")
A("")

# ---------------- 1. Collapse statistics ----------------
A("## 1. Collapse statistics (fixed U24: L=128, KV slice W=128, A=24)")
A("")
A("Collapse criterion: streamed WER > 30% **and** > whole single-shot WER by > 25 pp (all clips have references). "
  "Out-of-set long clips: 20 test-clean + 20 test-other sampled across all out-of-set rows with duration >= 9 s "
  "(pools: 673 clean / 595 other >= 9 s after excluding 180-set stride-21/48 and 60+30 stride-43/97 subsets); selected clips flagged as out-of-set. "
  "Known set = previously failing / special test-clean rows {258, 567, 1008, 1029, 1455, 1533, 1701} (1455 is out-of-set and known to collapse under L128).")
A("")
A("| Group | n | audio s | collapses | stream WER/CER % | whole single-shot WER/CER % |")
A("|---|---|---|---|---|---|")
for label, rows in (("out-of-set long — clean (>=9 s)", clean_long), ("out-of-set long — other (>=9 s)", other_long),
                    ("**out-of-set long — all**", long_all), ("out-of-set long — good only", [(k, v) for k, v in long_all if not is_collapse(v)]),
                    ("known special clips (7)", known), ("60+30 representative sample", sample),
                    ("out-of-set short (1.5–4.5 s)", short), ("synthetic silence-padded speech", synth_speech)):
    ws, ww = wc(rows, "stream_text"), wc(rows, "whole_text")
    A(f"| {label} | {len(rows)} | {sum(v['dur_s'] for k, v in rows):.1f} | {sum(1 for k, v in rows if is_collapse(v))} | {pct(ws[0])} / {pct(ws[1])} | {pct(ww[0])} / {pct(ww[1])} |")
A("")
A("Collapse details:")
A("")
A("| Clip | dur s | chunks | collapse start chunk | zero-token run len | chunk_tokens | tokens before / pre-collapse rate | overall tokens/s | stream WER % | whole WER % | cos mean / min vs whole |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
for k, v in coll:
    z0 = det["collapse_info"][k]["collapse_start_chunk"]
    rows = v["rows"]
    pre_tok = rows[z0 - 1]["cum_tokens"] if z0 and z0 > 0 else 0
    pre_t = rows[z0 - 1]["audio_end_s"] if z0 and z0 > 0 else 0.0
    A(f"| {k} | {v['dur_s']:.2f} | {v['n_chunks']} | {z0} | {v['n_chunks']-z0} | {v['chunk_tokens']} | {pre_tok} / {pre_tok/max(pre_t,1e-9):.2f} tok/s | "
      f"{v['stream_tokens']/v['dur_s']:.2f} | {100*v['stream_wer']:.1f} | {100*v['whole_wer']:.1f} | {v['cos_mean']:.3f} / {v['cos_min']:.3f} |")
A("")
A("- Both collapses are **early-prefix + full trailing blank runs**: 1790 emits 32 tokens in chunks 0–4 (pre-collapse rate 5.0 tok/s, normal) then 0 tokens in chunks 5–10 (6 chunks, 7.68 s); "
  "1455 emits 39 tokens in chunks 0–6 (4.35 tok/s) then 0 tokens in chunks 7–16 (10 chunks, 12.8 s). Failures start mid-utterance, never at the tail.")
A("- Encoder-frame divergence vs whole single-shot (diagnostic only): good long clips cos_mean 0.744–0.958 (median 0.872); the chunk preceding collapse diverges sharply — "
  "1790 chunk 4 cos_mean 0.354 / cos_min -0.069 / maxabs 0.64 (where tokens drop 8→2 and p_blank jumps 0.016→0.718); 1455 chunk 6 cos_mean 0.677 / cos_min 0.152 / maxabs 0.37 (tokens 8→1). "
  "Collapse chunks then show normal frame norms (~2.0–2.45) and speech-level mel energy but joiner blank probability 0.988–0.999 (blank logit margin +8.7..+10.3) — "
  "encoder frames are OOD/blank-like for the joiner, not silence and not a decoder predictor loop.")
A("")

# ---------------- 2. Detector ----------------
A("## 2. Streaming-only collapse detector")
A("")
A("Signals collected per chunk (no reference needed): tokens emitted, cumulative tokens, joiner stats (n_joins, n_blank_joins, mean softmax p_blank, mean blank logit margin, max p_nonblank), "
  "encoder core-frame stats (norm/abs mean), and input energy proxies over the chunk's core audio (raw-mel max/mean, raw audio RMS/peak).")
A("")
A("Signal observations on the probe data:")
A("- `raw_mel_max` (max raw log-mel bin over the chunk's core mel frames) is a clean speech gate: good long chunks p1/p10/p50 = -11.2 / -2.16 / -0.69; "
  "silent zero-padded chunks = -16.64 (including 3 initial + 2 mid silence-padded chunks and all pure-silence clips); collapse chunks = -2.8..-0.7. "
  "Loud white noise reaches -5.0..-4.8 but emits 0 tokens from the start, which the `cum_tokens >= 3` prior gate excludes.")
A("- **Every zero-token speech-active chunk in good clips is the final tail chunk** (16 such chunks across 16/93 good clips; 1–3 joins, p_blank 0.99–1.0, margin 10–17). "
  "So single-chunk blank-confidence or a single zero-token chunk is normal at utterance end; two consecutive speech-active zero-token chunks never occur in good clips (max run = 1).")
A("- Cumulative tokens/sec is NOT discriminative (1790 overall 2.30 tok/s, 1455 1.83 tok/s); trailing-window tokens per speech-second collapses to 0.")
A("- Joiner p_blank/margin are excellent confirming features during collapse (p_blank 0.988–0.999, margin +8.7..+10.3) but their normal tail-chunk false positives make them unsuitable as the primary trigger; "
  "encoder-frame norm anomaly is not reliable (collapse frames norm 2.0–2.45, similar to good p10–p90 2.05–2.54).")
A("")
A("Rule grid (evaluated online chunk-by-chunk on 2 collapsing clips; negatives = 93 good speech clips [39 out-of-set long good + 6 known good + 16 short + 30 60+30 sample + 2 silence-padded speech] + 6 synthetic silent/noise clips):")
A("")
A("| Rule | TPR | latency (chunks after first zero-token chunk) | flags (chunk / audio s / reason) | FP good speech | FP silent/noise |")
A("|---|---|---|---|---|---|")
for rname, r in det["rules"].items():
    fl = "; ".join(f"{k}→ch{x['flag_chunk']}/{next((vv['rows'][x['flag_chunk']]['audio_end_s'] for kk, vv in long_all+known if kk==k), None)}s/{x['reason']}" for k, x in r["flags_collapse"].items())
    A(f"| {rname} | {r['TP']}/{r['n_collapse']} | {r['latency_chunks']} | {fl} | {r['FP_good_speech']}/{r['n_good_speech']} (long {r['FP_long']}, known {r['FP_known']}, short {r['FP_short']}, sample {r['FP_sample60_30']}, synthSpeech {r['FP_synth_speech']}) | {r['FP_nonspeech']}/{r['n_nonspeech']} |")
A("")
A("- **Recommended detector `Z_K2` (with optional W4/finish belt)**: flag when `cum_tokens >= 3` and the last **2 consecutive chunks** both have `tokens_emitted == 0` and are speech-active (`raw_mel_max > -12.0`). "
  "TPR 2/2, FPR 0/93 good speech + 0/6 nonspeech, detection at chunk 6 (8.96 s, 13.93 s clip) for 1790 and chunk 8 (11.52 s, 21.25 s clip) for 1455 — **2.56 s after collapse start** "
  "(collapse start chunks 5 / 7 at 6.40 s / 8.96 s; flag at end of the next chunk; equivalently 1.28 s after the first zero-token chunk completes; the flag itself arrives with the 1.28 s chunk cadence). "
  "Gate sensitivity: raw_mel_max gate -14 / -12 / -10 all give TP 2/2, FP 0/93 + 0/6.")
A("- `R_W4<0.3` (trailing 4 chunks tokens per speech-second < 0.3, speech_sec >= 2.0, cum_tokens >= 3) gives identical 2/2 TP and 0/93 FP; it is used as the finish-of-utterance belt "
  "(`finish_rate`) to also catch partial collapses that emit occasional tokens instead of pure zero runs. `Z_K3`/`Z_K4` cost +1/+2 chunks latency for no FPR gain; `B(p>=0.98,m>=5)` alone is rejected (15/93 FP; 16/93 clips have a blank final tail chunk).")
A("")

# ---------------- 3. Alternative configs + fallback ----------------
A("## 3. Alternative configs & fallback re-decode")
A("")
A("Per-collapse rescue by alternative streaming configs (same dynamic session, buffered mel):")
A("")
A("| Clip | fixed U24 (L128 s128 A24) | A=32 L128 s128 | A=28 L128 s128 | A=24 L64 s64 | A=24 L32 full | whole single-shot |")
A("|---|---|---|---|---|---|---|")
for k, v in coll:
    alt = pl.get("alt_configs", {}).get(k, {})
    def cell(c):
        r = alt.get(c)
        return f"{r['tokens']} tok / {100*r['wer']:.1f}%" if r else "—"
    w = {vv["tag"] + ":" + str(vv["idx"]): vv for vv in items.values()}.get(k)
    A(f"| {k} | {v['stream_tokens']} tok / {100*v['stream_wer']:.1f}% | {cell('A32_L128_s128')} | {cell('A28_L128_s128')} | {cell('A24_L64_s64')} | {cell('A24_L32_full')} | {w['whole_tokens'] if w else '—'} words / {100*v['whole_wer']:.1f}% |")
A("")
A("- No single alternative streaming config rescues both: 1790 is rescued by A=28 or L=32 (0.0%) but fails under A=32 and L=64; 1455 is rescued by A=32/L=64/L=32 (2.0%) but only partially by A=28 (14.3%). "
  "Whole single-shot recovers both cleanly (0.0% / 2.0%) at lower cost (~0.096–0.109 RTF vs 0.22–0.33 RTF for re-streaming) → **whole-file single-shot is the fallback**; re-stream alt config is rejected as fragile and slower.")
A("")
A("Fallback policy simulated: if detector flags the utterance (online or at finish), final transcript = whole single-shot (`single_shot_encode` + `batch_tdt`, fresh predictor state) on buffered utterance mel; else streaming transcript unchanged.")
A("")
A("| Group | n | audio s | flagged / rate | stream WER/CER % | whole single-shot WER/CER % | **with detector+fallback WER/CER %** | fallback extra compute |")
A("|---|---|---|---|---|---|---|---|")
for g, r in fb["groups"].items():
    A(f"| {g} | {r['n']} | {r['audio_s']:.1f} | {r['n_flagged']} ({100*r['fallback_rate']:.1f}%) | {pct(r['WER_stream'])} / {pct(r['CER_stream'])} | {pct(r['WER_whole'])} / {pct(r['CER_whole'])} | "
      f"**{pct(r['WER_fallback'])} / {pct(r['CER_fallback'])}** | {r['fallback_extra_s']:.2f} s total; {r['extra_RTF_over_all_audio']:.4f} RTF over all audio ({r['fallback_overhead_pct_of_stream_compute']:.1f}% of stream compute) |")
A(f"| synthetic silence/noise | 6 | 60.0 | 0 (0.0%) | — | — | — (0 flags) | 0 |")
A("")
A("- Combined across all 95 speech clips tested (996.5 s audio): 2 flagged (2.1%) — only the two collapsing clips (1/40 out-of-set long = 2.5%; 1/7 known-enriched; 0/30 60+30 sample; 0/16 short; 0/2 silence-padded speech; 0/6 silent/noise). "
  "Extra compute on flagged clips only: 1.52 s for 1790 (13.9 s) and 2.04 s for 1455 (21.3 s) = 3.56 s total = **0.0036 RTF over all audio / 1.24% of streaming compute**.")
A("- Per-collapse recovery: `test-clean_long:1790` WER 65.6% → 0.0% (whole), detected chunk 6 / 8.96 s, extra 1.52 s; `known:1455` WER 63.3% → 2.04% (whole, 1 word), detected chunk 8 / 11.52 s, extra 2.04 s. "
  "Known-7 after fallback: 2.25% WER / 0.76% CER (better than whole-7 2.62% because unflagged known clips keep slightly better streaming hyp, e.g. 567 0.0% vs whole 2.0%).")
A("- No regression on the 30-clip 60+30 sample (0 flags; stream 2.95/1.04% unchanged; whole 2.30/1.07%) or short/silence-padded clips (0 flags).")
A("")

# ---------------- 4. Integration contract ----------------
A("## 4. Recommended integration contract for `frost/stream/stateful_encoder.py`")
A("")
A("**A. Required base runner/config fix (already evaluated in stateful_fix, must be in the module before hardening):**")
A("1. `StreamConfig` for U24: `left_cache=128` (currently 32). For U16-family require `lookahead >= 20` (A=16 is unreliable on long clips regardless of L/static DQL).")
A("2. KV cache slicing in `StatefulParakeetEncoder._run_chunk`: keep `W = left_cache` (128) frames only. After `present_key/value` (length `past_len + E`), retain `keep = min(past_len + core, W)` frames (slice `lo = past_len + core - keep : hi = past_len + core`); "
  "pass `cache_len = past_len` (kept frames, not absolute count) in feeds and build `make_attn_mask(E, past_len, left_cache)`; track absolute emitted frames separately (`cache_len_abs`) for mel scheduling / `pos_core` / `T_expected`. "
  "With `W == left_cache` the attended key set and relative positions equal full-cache L; verified transcript-equal with frame maxabs ≤0.04–0.057, TV chunks bounded (~305–346 ms vs 400–460 ms unbounded).")
A("")
A("**B. Per-chunk information the session must expose (additions to `ChunkResult` / `StepResult`):**")
A("- `ChunkResult.tokens_emitted: int` (= `len(ch.tokens)`), `tokens_cumulative: int`; existing fields `chunk`, `core`, `cache_len_after`, `audio_ready_s`, `enc_s`, `dec_s`, `frames` stay.")
A("- `ChunkResult.speech_active: bool` + `raw_mel_max: float`: computed inside `_process_raw` from the *raw* log-mel frames belonging to this chunk's core frames (max over bins/frames; chunk 0 core raw-mel range `[0, 8*core)`, later chunks `[8*cache_len_abs, 8*(cache_len_abs+core))`). "
  "`speech_active = raw_mel_max > -12.0` (sensitivity -14/-10 identical on probe). Alternatively expose `audio_rms` from buffered audio; raw_mel_max is preferred (no extra audio dependency; silence-padded chunks are -16.64).")
A("- Optional joiner stats via `IncrementalTDT.feed(return_stats=True)` / `ChunkResult.joiner = {n_joins, n_blank_joins, p_blank_mean, margin_blank_mean}` — only for logging/diagnostics; NOT required by the recommended detector.")
A("- `StepResult.collapse_alert: Optional[dict] = {chunk, audio_end_s, reason, tokens_cumulative, speech_sec}` set on the step where the detector first fires; session properties `session.collapse_flagged: bool`, `session.collapse_alert`.")
A("- Session buffer for fallback: keep raw 16 kHz audio (`self._audio_buf`, ~64 KB/s → ~1.0 MB for 16 s; UtteranceNormalizer mode already does this) or normalized mel buffer (~0.5 MB/10 s). "
  "For parity with the validated whole baseline, buffer raw audio and at fallback compute `mel_frontend(audio)` + `single_shot_encode(encoder.session, mel)` + `batch_tdt(tdt_decoder, frames)`; if the live session uses running normalization, use the same normalized mel buffer for both streaming and fallback (semantics consistent; whole-utterance normalization gives the reported 2.54/2.31% baseline and probe 2.32% whole WER).")
A("")
A("**C. Detector state machine (per utterance, reset in `reset()`):**")
A("```")
A("GATE_RAW_MEL_MAX = -12.0   # dB log-mel max over core raw mel frames")
A("MIN_PRIOR_TOKENS = 3       # ignore pure noise/silence and initial silence")
A("ZERO_RUN_K = 2             # consecutive speech-active zero-token chunks")
A("FIN_W = 4; FIN_MIN_SPEECH_S = 2.0; FIN_RATE = 0.3   # optional finish/trailing belt")
A("per chunk chunk_result:")
A("    speech = chunk_result.raw_mel_max > GATE_RAW_MEL_MAX")
A("    if chunk_result.tokens_emitted == 0 and speech: zero_speech_run += 1")
A("    else: zero_speech_run = 0")
A("    tokens_total += chunk_result.tokens_emitted; speech_sec += core*0.08 if speech else 0")
A("    if not flagged and tokens_total >= MIN_PRIOR_TOKENS and zero_speech_run >= ZERO_RUN_K:")
A("        flag('zero_run_2', chunk, audio_end_s, tokens_total, speech_sec)")
A("at finish() if not flagged (trailing belt):")
A("    window = last FIN_W chunks; speech_win_s = sum(core*0.08 for speech-active chunks in window)")
A("    if tokens_total >= MIN_PRIOR_TOKENS and speech_win_s >= FIN_MIN_SPEECH_S and sum(tokens in window)/speech_win_s < FIN_RATE:")
A("        flag('finish_rate', last_chunk, audio_end_s, ...)")
A("```")
A("- Flag timing: **online mid-stream** as soon as the 2nd consecutive speech-active zero-token chunk finishes (audio time 8.96 s for 13.93 s clip; 11.52 s for 21.25 s clip; 2.56 s after collapse start). "
  "Do NOT run fallback mid-stream (whole-file needs the complete utterance); keep streaming for provisional display or mark the utterance as pending-finalization, and run fallback **once in `finish()`** (whether flagged mid-stream or by finish-rate belt). "
  "Fallback latency added at end = whole encode ~0.096–0.109 × audio duration + decode (~1.5 s on a 14 s clip, ~2.0 s on a 21 s clip; single ORT session, no model rebuild).")
A("")
A("**D. Emitting fallback text to the live UI / server:**")
A("- Keep the existing append-only `TokenEvent` stream as provisional display while streaming. If `collapse_alert` fires mid-stream, do not commit those tokens as final; keep the utterance open for replacement.")
A("- In `finish()`: if `collapse_flagged`, compute `fallback_text = batch_tdt(tdt_decoder, single_shot_encode(encoder.session, fallback_mel))[0]`; return a `StepResult`/`FinishResult` with "
  "`text = fallback_text`, `provisional_text = self.tdt.text`, `replaced_provisional = True`, `text_source = 'fallback_whole'`, `collapse_alert = {...}`, `fallback_elapsed_s`; append-only session text for that utterance is replaced, not concatenated.")
A("- Server/UI contract: emit a single `final_replace` event `{utterance_id, text, text_source: 'fallback_whole', replaced_commits: n, alert: {...}}` that replaces the whole utterance bubble/committed text; previously pushed provisional tokens for that utterance are discarded. "
  "If the UI can only append, hold final commit until `finish()` for clips still open (no extra end-to-end delay for normal clips; flagged clips wait ~0.1×duration longer).")
A("- Thresholds summary: `raw_mel_max > -12.0`, `cum_tokens >= 3`, `K=2` consecutive speech-active zero-token chunks (online); optional finish belt `W=4`, `speech_sec >= 2.0`, `tokens/speech_sec < 0.3`. "
  "Expected fallback rate on long clips ~2–5% (1/40 out-of-set long, 2/47 with known); 0/30 60+30 sample, 0/16 short, 0/6 silent/noise; overhead ~0.9–1.2% of streaming compute on long-clip sets (0.0036 RTF over all audio across 95-clip probe).")
A("")

# ---------------- 5. Residual risks ----------------
A("## 5. Residual risks & caveats")
A("")
A("- **Few collapse events (2)** — TPR/FPR estimates are exact on 2 positives / 99 negatives; out-of-set long collapse rate 1/40 has wide 95% CI (0.4–12.9%). More long clips (673 clean + 595 other >=9 s available) would tighten the rate.")
A("- **Very late / very short collapses**: if a collapse starts in the final 1–2 chunks, the K=2 zero-run rule may not fire before finish; the trailing finish-rate belt catches it only when trailing speech-active seconds >= 2.0 s. Collapses losing only the last 1.3 s are not detected (and contribute less WER). "
  "Non-speech / loud noise is deliberately never flagged because `cum_tokens >= 3` is required; silent/silence-padded audio is protected by the raw-mel speech gate (zero chunks have raw_mel_max -16.64).")
A("- **Fallback semantics**: whole single-shot uses utterance-level normalization; in live `running`-normalizer mode, fallback should either use buffered raw audio + `mel_frontend` (this requires buffering raw audio) or whole single-shot on the running-normalized mel buffer (evaluated streaming WER harness here is utterance-normalized). "
  "Whole single-shot on the same probe: 2.32% long-40, 2.62% known-7 (before fallback replacing only flagged) — fallback is near the whole baseline, not zero-error.")
A("- **Fixed config still collapses at ~2–5% on long out-of-set clips**; detector+fallback mitigates accuracy (long-40 WER 4.09→2.81%, known-7 13.48→2.25%) but not the root encoder fragility. "
  "Detector thresholds calibrated on probe (93 good speech + 6 nonspeech); monitor `raw_mel_max` gate and zero-run length in live logs and retune if speech-level / normalizer changes.")
A("- **Harness**: utterance pop-norm mel, threads=2, dynamic DQL, fixed U24 L128/W128/A24; probe selection is 20 clean + 20 other spread across out-of-set >=9 s rows (not all 1268 clips); known set is failure-enriched; timing numbers subject to host noise (not the focus here).")
A("")
A("## 6. Artifacts (temp dir `stateful_harden/`)")
A("")
A("- Scripts: `select_clips.py`, `harden_lib.py`, `probe_long.py`, `probe_sample.py`, `analyze_detector.py`, `explore_detect.py`, `stats_extra.py`, `make_report_harden.py`")
A("- Data/JSONs: `harden_sets.json`, `probe_long.json`, `probe_sample.json`, `detector_results.json`, `fallback_results.json`, `summary.json`")
A("- Logs: `probe_long.log`, `probe_sample.log`")

(HD / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# summary.json
summary = {
    "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    "fixed_config": {"name": "U24_fix", "Q": 16, "A": 24, "L": 128, "kv_slice_W": 128, "normalizer": "utterance pop-norm harness"},
    "collapse_rate": {
        "out_of_set_long_40": {"n": 40, "collapses": 1, "rate": 0.025, "wilson95": [0.0044, 0.1288],
                               "clean": "1/20", "other": "0/20", "collapsed_clips": ["test-clean_long:1790"]},
        "known_7": {"n": 7, "collapses": 1, "collapsed_clips": ["known:1455"]},
        "combined_long_out_plus_known": {"n": 47, "collapses": 2, "rate": 0.0426, "wilson95": [0.0117, 0.1425]},
        "sample60_30": {"n": 30, "collapses": 0},
        "short_16": {"n": 16, "collapses": 0},
        "synth_speech_2": {"n": 2, "collapses": 0},
        "synth_silence_noise_6": {"n": 6, "collapses": 0},
        "collapse_details": {k: {kk: v.get(kk) for kk in ("dur_s", "n_chunks", "chunk_tokens", "stream_tokens", "stream_wer", "whole_wer", "cos_mean", "cos_min")} | {"collapse_start_chunk": det["collapse_info"][k]["collapse_start_chunk"]} for k, v in coll},
    },
    "detector": {
        "recommended": {"name": "Z_K2", "gate_raw_mel_max": -12.0, "min_prior_tokens": 3, "zero_run_K": 2,
                        "finish_belt": {"W": 4, "min_speech_sec": 2.0, "tokens_per_speech_sec_lt": 0.3}},
        "TP": 2, "n_collapse": 2, "FPR_good_speech": 0, "n_good_speech": 93, "FPR_nonspeech": 0, "n_nonspeech": 6,
        "detection": fb.get("per_collapse"),
        "rules": {k: {kk: v[kk] for kk in ("TP", "n_collapse", "latency_chunks", "FP_good_speech", "FP_long", "FP_known", "FP_short", "FP_sample60_30", "FP_synth_speech", "FP_nonspeech")} for k, v in det["rules"].items()},
    },
    "fallback": {"type": "whole single-shot encoder + batch greedy TDT on buffered utterance", "groups": fb["groups"], "per_collapse": fb.get("per_collapse"),
                 "alt_configs_on_collapses": pl.get("alt_configs")},
    "integration_contract": {
        "fields": ["ChunkResult.tokens_emitted", "ChunkResult.tokens_cumulative", "ChunkResult.speech_active", "ChunkResult.raw_mel_max",
                   "StepResult.collapse_alert", "session.collapse_flagged", "FinishResult.text_source/replaced_provisional/provisional_text"],
        "thresholds": {"raw_mel_max_gt": -12.0, "cum_tokens_ge": 3, "zero_run_K": 2, "finish_W": 4, "finish_min_speech_s": 2.0, "finish_rate_lt": 0.3},
        "trigger": "online flag mid-stream; run fallback once at finish(); replace whole utterance final text with fallback via final_replace event"},
}
(HD / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", HD / "REPORT.md", "and", HD / "summary.json")
