"""Build wave9_bench CSV/JSON deliverables from committed + verified numbers (no model runs)."""
import csv, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
sys.path.insert(0, str(ROOT))

META = {
    "wave": "wave9_bench",
    "generated": "2026-12-18",
    "repo_commit": "4f3f4e4",
    "engine": "frost.stream.stateful_encoder.StatefulParakeetSession U24 (Q16 A24 L128 W128 chunk_full) + graph_opts=(linpos_cache,dw_exact,nomask) + incremental greedy TDT + collapse detector/fallback; optional display-only provisional M8/U8; derived formatting/structural views",
    "hardware": "Intel i3-1115G4 (2P/4L, AVX-512 VNNI), 8 GB RAM, Windows 11, onnxruntime 1.22.0 CPU EP, onnx 1.23.2, sherpa-onnx 2.0.4; threads=2 inter=1; shared heavy_eval.lock; in-memory model",
    "normalizer": "frost.wer (NFKC, lowercase, punctuation->space, combining marks kept; no number normalization)",
    "provenance_tags": {"C": "committed in repo docs/ or results/", "T": "temp artifact under LOCALAPPDATA/Temp/opencode referenced by committed docs", "W": "external web publication (accessed 2026-12-18)", "n/m": "not measured in committed results"},
}

SETS = {
    "libri60_30": {"clips": 90, "clips_clean": 60, "clips_other": 30, "audio_s": 626.76, "audio_s_clean": 417.71, "audio_s_other": 209.05, "ref_words": 1748, "ref_words_clean": 1141, "ref_words_other": 607, "chunks": 536, "notes": "test-clean n=60 + test-other n=30 stride sample (43/97)"},
    "libri180": {"clips": 180, "clips_clean": 120, "clips_other": 60, "audio_s": 1209.65, "audio_s_clean": 836.76, "audio_s_other": 372.89, "ref_words": 3372, "ref_words_clean": 2314, "ref_words_other": 1058, "chunks": 1030, "notes": "test-clean n=120 + test-other n=60 stride sample (21/48); only 3 clean clips overlap with 60+30"},
    "tv": {"clips": 1, "audio_s": 43.375, "ref_words": 164, "chunks": 34, "notes": "testing_video_english_16k.wav; reference = results/parakeet06b_v2_local.json:testing_video_text (sherpa offline decode)"},
    "monsoon6": {"clips": 6, "audio_s": 36.84, "ref_words": 94, "chunks": 32, "notes": "first 6 sorted wavs in Temp/opencode/monsoon"},
    "long27": {"clips": 27, "audio_s": 421.74, "chunks": 341, "notes": "known-7 + 10 out-of-set clean + 10 out-of-set other (>=9 s)"},
    "long40": {"clips": 40, "audio_s": 588.52, "notes": "20 clean + 20 other out-of-set >=9 s"},
    "known7": {"clips": 7, "audio_s": 104.32, "notes": "failure-enriched special clips {258,567,1008,1029,1455,1533,1701}"},
    "sample30": {"clips": 30, "audio_s": 212.92, "notes": "60+30 representative sample"},
    "short16": {"clips": 16, "audio_s": 54.26, "notes": "out-of-set 1.5-4.5 s"},
    "synth_speech2": {"clips": 2, "audio_s": 36.45, "notes": "silence-padded speech"},
    "synth_silence_noise6": {"clips": 6, "audio_s": 60.0, "notes": "silent/noise"},
    "provisional6": {"clips": 6, "audio_s": 75.81, "ref_words": 274, "notes": "5 Libri (clean 0/873/1746; other 0/1469) + TV"},
    "monsoon20": {"clips": 20, "notes": "first 20 sorted Monsoon wavs (legacy native endpoint comparison)"},
}

# ---------------- accuracy rows (long format) ----------------
# wer/cer values in percent; clean/other for Libri sets; all for single sets
A = []
def acc(set_id, system, wer_clean=None, cer_clean=None, wer_other=None, cer_other=None, wer_all=None, cer_all=None,
        enc_rtf=None, e2e_rtf=None, chunk_mean_ms=None, chunk_p95_ms=None, status="", source="", note=""):
    A.append(dict(set=set_id, system=system, wer_clean_pct=wer_clean, cer_clean_pct=cer_clean, wer_other_pct=wer_other,
                  cer_other_pct=cer_other, wer_pct=wer_all, cer_pct=cer_all, enc_rtf=enc_rtf, e2e_rtf=e2e_rtf,
                  chunk_mean_ms=chunk_mean_ms, chunk_p95_ms=chunk_p95_ms, status=status, source=source, note=note))

s = "libri60_30"
acc(s, "Parakeet-TDT-0.6B-v2 int8, sherpa direct offline whole-file", 2.45, 0.86, 2.80, 0.92, source="C: docs/COMBINED_STREAMING_SWEEP_REPORT.md (prior numbers)", status="frozen offline reference", note="RTF not reported for 90 set; 180-set direct RTF 0.117/0.121")
acc(s, "Matched manual harness whole single-shot (utterance pop-norm + batch TDT)", 2.54, 0.96, 2.31, 0.75, enc_rtf=0.092, e2e_rtf=0.101, source="C: results/combined_stream_eval_baseline.json", status="matched offline reference", note="enc RTF 0.0896 clean / 0.1045 other; e2e 0.0935 / 0.1092")
acc(s, "One-shot block-chunk mask Q16 L32 (no streaming boundary)", 3.33, 1.49, 5.44, 2.85, enc_rtf=0.087, source="C: docs/COMBINED_STREAMING_SWEEP_REPORT.md", status="reference row", note="enc RTF 0.0885 / 0.0858")
acc(s, "U24 pre-fix L=32 unbounded KV (superseded)", 2.63, 1.10, 2.97, 0.98, enc_rtf=0.2175, e2e_rtf=0.2216, chunk_mean_ms=255.1, chunk_p95_ms=356.3, source="C: results/combined_stream_eval_sweep_q16.json", status="superseded", note="enc 0.2130/0.2220; chunk 247.9/337.7 clean, 262.2/374.8 other")
acc(s, "U24 fixed (L=128 W=128 A=24), pre-graph-opt", 2.63, 1.10, 3.13, 1.08, enc_rtf=0.2715, source="C: results/stateful_fix_summary.json P3; T: graph_opt/integration_verify_libri90.json (baseline arm)", status="fixed baseline", note="enc RTF 0.3021/0.2408 (fix eval) and 0.2608/0.2426 (integration baseline arm); range 0.241-0.302")
acc(s, "U24 fixed + graph opts (CURRENT, default)", 2.63, 1.10, 3.13, 1.08, enc_rtf=0.1716, e2e_rtf=0.1799, chunk_mean_ms=200.6, chunk_p95_ms=284.0, source="C: docs/GRAPH_OPT_INTEGRATION_REPORT.md; T: graph_opt/integration_verify_libri90.json", status="CURRENT", note="clean enc 0.1736 e2e 0.1823 chunk 202.0/288.1; other enc 0.1675 e2e 0.1752 chunk 197.8/264.2; 90/90 transcripts identical to fixed U24; quiet-window eval enc 0.1563 e2e 0.1648 chunk 182.8/247.0 (C: GRAPH_OPTIMIZATION_REPORT.md)")
acc(s, "U16 legacy (Q16 A16), sweep L=32", 3.77, 1.46, 3.29, 1.28, enc_rtf=0.1852, e2e_rtf=0.1892, chunk_mean_ms=217.2, chunk_p95_ms=282.7, source="C: results/combined_stream_eval_sweep_q16.json; docs/STATEFUL_FIX_REPORT.md", status="rejected/unreliable", note="enc 0.1831/0.1873; chunk 213.1/276.7 clean, 221.2/288.7 other")

s = "libri180"
acc(s, "Parakeet-TDT-0.6B-v2 int8, sherpa direct offline whole-file", 2.59, 0.71, 3.12, 1.17, enc_rtf=None, e2e_rtf=None, source="C: results/libri_bench_direct.json", status="frozen offline reference", note="RTF 0.117 clean / 0.121 other (decode 97.9 s / 45.1 s)")
acc(s, "Matched manual harness whole single-shot", source="n/m", status="not measured", note="no committed whole single-shot run on the 180 subset")
acc(s, "Shipped Frost VAD session wave7 (5120-sample pushes)", 3.28, 1.78, 4.73, 2.41, source="C: results/libri_bench_session_wave7.json", status="legacy shipped pipeline", note="wall RTF 0.507/0.497; lag p50 2.04/1.64 s, p95 7.36/6.88 s")
acc(s, "U24 pre-fix L=32", 3.80, 2.23, 4.06, 2.03, enc_rtf=0.2367, e2e_rtf=0.2415, chunk_mean_ms=279.3, chunk_p95_ms=444.6, source="C: results/stateful_validate_summary.json", status="superseded (had truncation)", note="clean inflated +1.34 pp by test-clean:1008 truncation (WER 72.1%); other chunk 275.1/400.1; clean excl. truncation 2.51%")
acc(s, "U24 fixed (L=128 W=128 A=24), pre-graph-opt", 2.46, 0.96, 3.31, 1.54, enc_rtf=0.2448, e2e_rtf=0.2497, chunk_mean_ms=286.6, chunk_p95_ms=417.3, source="C: results/stateful_fix_summary.json P4", status="fixed baseline", note="clean enc 0.2424 e2e 0.2472 chunk 286.1/414.6; other enc 0.2472 e2e 0.2521 chunk 287.1/419.9")
acc(s, "U24 fixed + graph opts (CURRENT)", 2.46, 0.96, 3.31, 1.54, source="C: stateful_fix_summary.json + GRAPH_OPT_INTEGRATION_REPORT.md (bit-exact parity)", status="CURRENT (carried over; not re-run on 180)", note="WER/CER identical by bit-exact graph identity; post-graphopt RTF not measured on 180")
acc(s, "U16 legacy (pre-fix)", 5.75, 4.73, 3.88, 2.47, enc_rtf=0.1900, chunk_mean_ms=222.5, chunk_p95_ms=303.1, source="C: results/stateful_validate_summary.json", status="rejected/unreliable", note="enc 0.2005/0.1794; chunk 236.6/334.6 clean, 208.4/271.6 other; 2 truncations inflate clean")

s = "tv"
acc(s, "Parakeet-TDT-0.6B-v2 int8, sherpa direct offline whole-file (rerun)", 0.00, 0.00, source="C: results/stateful_validate_summary.json", status="frozen offline reference / defines ref", note="decode 7.82 s, RTF 0.180")
acc(s, "Matched manual harness whole single-shot", 1.22, 1.13, enc_rtf=0.2381, e2e_rtf=0.2437, source="C: results/stateful_validate_summary.json", status="matched offline reference", note="2 word edits vs ref")
acc(s, "Masked R16 reference (sherpa direct on masked encoder, committed, not rerun)", 2.44, 0.50, enc_rtf=0.132, source="C: results/stateful_validate_summary.json; results/causal_mask_experiment.json", status="reference row")
acc(s, "U24 pre-fix L=32 (validation)", 3.66, 1.00, enc_rtf=0.3606, e2e_rtf=0.3673, chunk_mean_ms=460.0, chunk_p95_ms=676.3, source="C: results/stateful_validate_summary.json", status="pre-fix (contended)", note="318 tokens; 34 chunks")
acc(s, "U24 fixed L=128 pre-graph-opt (fix eval / timing compare)", 3.66, 1.00, enc_rtf=0.2711, e2e_rtf=0.2771, chunk_mean_ms=345.8, chunk_p95_ms=571.6, source="C: results/stateful_fix_summary.json P2 + timing_compare_2rep_means", status="fixed baseline", note="314 tokens; 2-rep enc RTF 0.239-0.298, chunk 305-380 / p95 358-612")
acc(s, "U24 fixed + graph opts (CURRENT) - sanity re-run this wave", 3.66, 1.00, enc_rtf=0.5209, e2e_rtf=0.5317, chunk_mean_ms=664.5, chunk_p95_ms=2268.6, source="T: wave9_bench/tv_sanity.json", status="CURRENT (text confirmed; timing contended)", note="text identical to fixed-L128 U24 hyp; 314 tokens 34 chunks 0 flags; load 28.7 s; p50 373.5 ms; timing NOT usable (host contention)")
acc(s, "U16 legacy", 6.10, 1.50, enc_rtf=0.3096, e2e_rtf=0.3173, chunk_mean_ms=395.0, chunk_p95_ms=491.7, source="C: results/stateful_validate_summary.json", status="rejected/unreliable", note="10 word edits vs 6")

s = "monsoon6"
acc(s, "Parakeet-TDT-0.6B-v2 int8, sherpa direct offline whole-file (rerun)", 6.38, 2.23, source="C: results/stateful_validate_summary.json", status="frozen offline reference", note="decode 4.61 s, RTF 0.125; = committed base 6.38/2.23")
acc(s, "Matched manual harness whole single-shot", 6.38, 2.43, enc_rtf=0.1216, e2e_rtf=0.1252, source="C: results/stateful_validate_summary.json", status="matched offline reference", note="1 word edit of 94")
acc(s, "Masked R16 reference (committed, not rerun)", 6.38, 2.43, source="C: results/stateful_validate_summary.json", status="reference row")
acc(s, "U24 pre-fix L=32 (validation)", 6.38, 2.43, enc_rtf=0.2527, e2e_rtf=0.2567, chunk_mean_ms=290.9, chunk_p95_ms=429.8, source="C: results/stateful_validate_summary.json", status="pre-fix")
acc(s, "U24 fixed L=128 pre-graph-opt (fix eval / timing compare)", 6.38, 2.43, enc_rtf=0.2975, e2e_rtf=0.3039, chunk_mean_ms=342.5, chunk_p95_ms=526.4, source="C: results/stateful_fix_summary.json P2 + timing_compare_2rep_means", status="fixed baseline", note="2-rep enc RTF 0.207-0.243, chunk 238-280 / p95 329-517")
acc(s, "U24 fixed + graph opts (CURRENT)", 6.38, 2.43, source="C: stateful_fix_summary.json + GRAPH_OPT_INTEGRATION_REPORT.md (bit-exact parity)", status="CURRENT (carried over; not re-run on Monsoon6)", note="WER/CER identical by bit-exact graph identity")
acc(s, "U16 legacy", 7.45, 2.84, enc_rtf=0.1864, e2e_rtf=0.1900, chunk_mean_ms=214.6, chunk_p95_ms=288.7, source="C: results/stateful_validate_summary.json", status="rejected/unreliable")

# long-27 raw
acc("long27", "U24 fixed + graph opts (raw streaming, no fallback)", wer_all=6.94, cer_all=5.27, enc_rtf=0.1842, e2e_rtf=0.1933, chunk_mean_ms=227.8, chunk_p95_ms=280.0, source="T: graph_opt/integration_verify_long.json; C: GRAPH_OPT_INTEGRATION_REPORT.md", status="CURRENT", note="27/27 transcripts identical baseline vs optimized; includes raw collapses known:1455 and test-clean_long:1790; out_clean10 6.64/5.41, out_other10 3.35/1.05, known7 13.48/11.99")

# robustness / fallback table
ROBUST = [
    dict(group="out_of_set_long_40", clips=40, audio_s=588.52, flagged=1, fallback_rate_pct=2.5, raw_wer=4.09, raw_cer=2.13, whole_wer=2.32, whole_cer=0.53, fallback_wer=2.81, fallback_cer=0.80, extra_compute_s=1.52, extra_rtf_over_all_audio=0.0026, overhead_pct_stream_compute=0.87, source="C: results/stateful_harden_summary.json"),
    dict(group="known_7", clips=7, audio_s=104.32, flagged=1, fallback_rate_pct=14.3, raw_wer=13.48, raw_cer=11.99, whole_wer=2.62, whole_cer=0.83, fallback_wer=2.25, fallback_cer=0.76, extra_compute_s=2.04, extra_rtf_over_all_audio=0.0195, overhead_pct_stream_compute=5.67, source="C: results/stateful_harden_summary.json"),
    dict(group="sample_60_30_30clips", clips=30, audio_s=212.92, flagged=0, fallback_rate_pct=0.0, raw_wer=2.95, raw_cer=1.04, whole_wer=2.30, whole_cer=1.07, fallback_wer=2.95, fallback_cer=1.04, extra_compute_s=0.0, extra_rtf_over_all_audio=0.0, overhead_pct_stream_compute=0.0, source="C: results/stateful_harden_summary.json"),
    dict(group="short_16", clips=16, audio_s=54.26, flagged=0, fallback_rate_pct=0.0, raw_wer=5.76, raw_cer=2.02, whole_wer=5.76, whole_cer=2.02, fallback_wer=5.76, fallback_cer=2.02, extra_compute_s=0.0, extra_rtf_over_all_audio=0.0, overhead_pct_stream_compute=0.0, source="C: results/stateful_harden_summary.json"),
    dict(group="synth_speech_2", clips=2, audio_s=36.45, flagged=0, fallback_rate_pct=0.0, raw_wer=1.16, raw_cer=1.30, whole_wer=1.16, whole_cer=1.30, fallback_wer=1.16, fallback_cer=1.30, extra_compute_s=0.0, extra_rtf_over_all_audio=0.0, overhead_pct_stream_compute=0.0, source="C: results/stateful_harden_summary.json"),
    dict(group="synth_silence_noise_6", clips=6, audio_s=60.0, flagged=0, fallback_rate_pct=0.0, source="C: results/stateful_harden_summary.json"),
    dict(group="all_95_speech_clips", clips=95, audio_s=996.47, flagged=2, fallback_rate_pct=2.1, extra_compute_s=3.56, extra_rtf_over_all_audio=0.0036, overhead_pct_stream_compute=1.24, source="C: docs/STATEFUL_HARDEN_REPORT.md; results/stateful_harden_summary.json"),
]
ROBUST_META = {
    "collapse_rate_out_of_set_long_40": {"collapses": 1, "n": 40, "rate_pct": 2.5, "wilson95_pct": [0.44, 12.88], "clean": "1/20", "other": "0/20", "clip": "test-clean_long:1790"},
    "collapse_rate_long_out_plus_known": {"collapses": 2, "n": 47, "rate_pct": 4.26, "wilson95_pct": [1.17, 14.25]},
    "detector": {"name": "Z_K2", "gate_raw_mel_max": -12.0, "min_prior_tokens": 3, "zero_run_K": 2, "finish_belt": {"W": 4, "min_speech_sec": 2.0, "tokens_per_speech_sec_lt": 0.3}, "TP": 2, "n_collapse": 2, "FPR_good_speech": "0/93", "FPR_nonspeech": "0/6", "flag_1790": {"chunk": 6, "audio_s": 8.96, "after_collapse_start_s": 2.56}, "flag_1455": {"chunk": 8, "audio_s": 11.52, "after_collapse_start_s": 2.56}},
    "fallback": "whole single-shot encoder + batch greedy TDT on buffered utterance at finish(); ~0.10 RTF; 1.52 s extra on 13.93 s clip, 2.04 s extra on 21.25 s clip",
    "live_running_norm_note": "frost_integration/live_smoke.json: 1790 and 1455 did not collapse under live running-Welford stream; fallback skipped in that smoke",
}

# ---------------- performance rows ----------------
P = []
def perf(set_id, run, enc_rtf=None, e2e_rtf=None, chunk_mean=None, chunk_p50=None, chunk_p95=None, chunk_max=None,
         dec_ms=None, py_ms=None, build_s=None, source="", note=""):
    P.append(dict(set=set_id, run=run, enc_rtf=enc_rtf, e2e_rtf=e2e_rtf, chunk_enc_ms_mean=chunk_mean, chunk_enc_ms_p50=chunk_p50,
                  chunk_enc_ms_p95=chunk_p95, chunk_enc_ms_max=chunk_max, dec_ms_mean=dec_ms, py_ms_mean=py_ms,
                  build_session_s=build_s, source=source, note=note))

perf("libri60_30", "U24 fixed + graph opts (CURRENT), integration verification", 0.1716, 0.1799, 200.6, 212.6, 284.0, 400.3, 5.78, 3.94, 10.07, "C: GRAPH_OPT_INTEGRATION_REPORT.md; T: graph_opt/integration_verify_libri90.json", "536 chunks; 626.76 s; 90/90 identical; clean enc 0.1736 chunk 202.0/288.1; other enc 0.1675 chunk 197.8/264.2")
perf("libri60_30", "U24 fixed + graph opts (CURRENT), quiet eval window (combo_exact)", 0.1563, 0.1648, 182.82, 196.22, 247.03, 378.58, None, 4.75, None, "C: GRAPH_OPTIMIZATION_REPORT.md; T: graph_opt/table.json", "quiet window 00:00-00:08; prefix 5.125 ms/chunk; cache 216.8 MB")
perf("libri60_30", "U24 fixed baseline (graph_opts=None), same window", 0.2547, 0.2650, 297.9, 305.3, 452.3, 1524.2, 6.50, 5.49, 7.55, "T: graph_opt/integration_verify_libri90.json baseline", "py 5.49 ms; dec 6.50 ms; 90/90 identical")
perf("long27", "U24 fixed + graph opts (CURRENT), integration verification", 0.1842, 0.1933, 227.8, 231.5, 280.0, 382.8, 5.32, 5.85, 8.57, "T: graph_opt/integration_verify_long.json; C: GRAPH_OPT_INTEGRATION_REPORT.md", "341 chunks; 421.74 s; 27/27 identical; known7 enc 0.1926 e2e 0.2018 chunk 236.4/292.6; out_clean 0.1831/0.1921 chunk 227.7/278.5; out_other 0.1799/0.1888 chunk 222.4/262.5")
perf("long27", "U24 fixed baseline (graph_opts=None), same window", 0.2472, 0.2577, 305.7, 314.2, 385.5, 474.4, 5.51, 7.46, 7.30, "T: graph_opt/integration_verify_long.json baseline", "")
perf("long27", "U24 fixed + graph opts quiet window (combo_exact)", 0.1678, 0.1780, 207.59, 210.23, 254.22, 292.03, None, 7.41, None, "T: graph_opt/table.json; C: GRAPH_OPTIMIZATION_REPORT.md", "prefix 7.446 ms/chunk; cache 240.4 MB")
perf("steady_chunk", "A/B E=40 past=128 T_total=168 n=15 warm cache: baseline", None, None, 346.2, 356.4, 396.1, None, None, None, 5.08, "T: graph_opt/integration_timing_mem.json", "peak_wset 2747 MB in this artifact")
perf("steady_chunk", "A/B steady chunk: optimized", None, None, 224.2, 236.6, 255.0, None, None, None, 6.51, "T: graph_opt/integration_timing_mem.json; C: GRAPH_OPT_INTEGRATION_REPORT.md", "-35.2%, 1.54x; first prefix 168 51.4 ms; cache 237.2 MB; RSS after stream18 2361 MB; stream18 enc RTF 0.1866")
perf("libri60_30", "U24 pre-fix L=32 (sweep)", 0.2175, 0.2216, 255.05, 268.95, 356.25, None, None, None, None, "C: results/combined_stream_eval_sweep_q16.json", "clean 0.2130/247.9/337.7; other 0.2220/262.2/374.8")
perf("libri60_30", "U24 fixed pre-graph-opt (fix eval)", 0.2715, 0.2795, 318.0, None, 613.8, None, None, None, None, "C: results/stateful_fix_summary.json P3", "clean 0.3021 chunk 351.5/818.3 (contended); other 0.2408 chunk 284.4/409.2")
perf("libri180", "U24 pre-fix L=32", 0.2367, 0.2416, 279.3, 271.3, 444.6, 1176.8, None, None, None, "C: results/stateful_validate_summary.json", "clean; other enc 0.2368 e2e 0.2416 chunk 275.1/400.1")
perf("libri180", "U24 fixed pre-graph-opt", 0.2448, 0.2497, 286.6, None, 417.3, None, None, None, None, "C: results/stateful_fix_summary.json P4", "clean 0.2424/0.2472 chunk 286.1/414.6; other 0.2472/0.2521 chunk 287.1/419.9; post-graphopt not re-run on 180")
perf("tv", "U24 pre-fix L=32 (validation)", 0.3606, 0.3673, 460.0, 443.7, 676.3, 794.8, None, None, None, "C: results/stateful_validate_summary.json", "contended window")
perf("tv", "U24 fixed L=128 pre-graph-opt (fix eval)", 0.2711, 0.2771, 345.8, None, 571.6, None, None, None, None, "C: results/stateful_fix_summary.json P2", "2-rep means: enc RTF 0.239-0.298, chunk mean 305-380, p95 358-612")
perf("tv", "U24 fixed + graph opts (CURRENT) sanity run (CONTENDED)", 0.5209, 0.5317, 664.5, 373.5, 2268.6, 3130.1, 13.8, None, 28.72, "T: wave9_bench/tv_sanity.json", "NOT usable for perf: heavy host contention; text identical to fixed L128 (3.66/1.00, 314 tokens, 34 chunks)")
perf("monsoon6", "U24 pre-fix L=32 (validation)", 0.2527, 0.2567, 290.9, 302.6, 429.8, 535.1, None, None, None, "C: results/stateful_validate_summary.json", "")
perf("monsoon6", "U24 fixed L=128 pre-graph-opt (fix eval)", 0.2975, 0.3039, 342.5, None, 526.4, None, None, None, None, "C: results/stateful_fix_summary.json P2", "2-rep means: enc RTF 0.207-0.243, chunk 238-280, p95 329-517; post-graphopt not re-run")
perf("libri180", "Shipped Frost VAD session wave7 (legacy)", None, 0.502, None, None, None, None, None, None, None, "C: results/libri_bench_session_wave7.json", "wall RTF 0.507 clean / 0.497 other")

LAT = {
    "cadence_s": 1.28, "lookahead_s": 1.92, "initial_window_s": 3.20, "intrinsic_lag_range_s": [1.92, 3.12],
    "libri60_30_current": {"token_window_lag_p50_p95_s": [2.246, 3.046], "token_window_lag_mean_s": 2.092,
                           "token_cont_lag_p50_p95_s": [2.478, 3.279], "token_burst_lag_p50_p95_s": [3.159, 3.927],
                           "first_token_cont_mean_p50_p95_s": [3.259, 3.413, 3.468], "first_token_burst_mean_p50_p95_s": [3.908, 4.057, 4.121],
                           "max_burst_backlog_s": 1.0009, "source": "T: graph_opt/integration_verify_libri90.json"},
    "long27_current": {"token_window_lag_p50_p95_s": [2.406, 3.126], "token_cont_lag_p50_p95_s": [2.662, 3.343],
                       "token_burst_lag_p50_p95_s": [3.311, 3.986], "first_token_cont_mean_p50_p95_s": [3.430, 3.432, 3.461],
                       "first_token_burst_mean_p50_p95_s": [4.070, 4.072, 4.101], "max_burst_backlog_s": 0.7445,
                       "source": "T: graph_opt/integration_verify_long.json"},
    "pre_fix_reference_latency_sweep": {"window_lag_p50_p95_s": [2.25, 3.05], "paced_cont_lag_p50_p95_s": [2.52, 3.33], "paced_burst_lag_p50_p95_s": [3.21, 3.98], "first_token_cont_p50_s": 3.46, "first_token_burst_p50_s": 4.10, "source": "C: LATENCY_SWEEP_REPORT.md sec 5"},
    "provisional_M8_display": {"first_visual_text_s_mean_all6": 2.225, "first_prov_text_s_mean_5long": 2.173, "baseline_first_text_5long_s": 3.560,
                               "visual_lag_wall_p50_p95_s": [1.726, 2.349], "visual_lag_intrinsic_p50_p95_s": [1.206, 1.766],
                               "baseline_committed_lag_wall_p50_p95_s": [2.770, 3.517], "committed_lag_dual_M8_p50_p95_s": [2.759, 3.444],
                               "dim_token_lifetime_p50_s": 1.066, "boundary_work_ms_mean_p95_max": [471.6, 570.5, 604.1], "source": "C: PROVISIONAL_DISPLAY_REPORT.md"},
}

MEMORY = {
    "startup_build_s_quiet": [6.5, 8.0], "startup_baseline_graph_opts_none_s_quiet": [5.1, 6.5],
    "integration_run_build_s": {"libri90": 10.07, "long27": 8.57, "baseline_libri90": 7.55, "baseline_long27": 7.30},
    "live_server_ready_s": [8.2, 8.7], "live_smoke_ready_s": 11.4,
    "rss_after_session_mb": [1976, 2014], "rss_after_full_cache_mb": [2350, 2361], "rss_live_server_after_load_mb": 2038,
    "transient_peak_wset_mb": 2550, "psutil_peak_wset_integration_timing_mem_mb": 2747,
    "cache_mb": {"integration_timing_mem": 237.2, "libri90_eval_combo": 216.8, "long27_eval_combo": 240.4},
    "serialized_graph_mb": 586.7, "serialized_graph_mb_before": 652.2, "graph_inputs": 101, "graph_outputs": 74, "graph_nodes": 5579,
    "model_files_bytes": {"encoder_int8_onnx": 652282309, "decoder_int8_onnx": 7257753, "joiner_int8_onnx": 1739080},
    "source": "C: GRAPH_OPT_INTEGRATION_REPORT.md; T: graph_opt/integration_timing_mem.json; C: INFERENCE_ENG_REPORT.md",
}

# ---------------- provisional rows ----------------
PROV = [
    dict(scenario="Committed-only U24 baseline", first_visual_text_s_mean=3.367, first_visual_text_s_5long=3.560, first_prov_text_s_mean=None,
         visual_lag_wall_p50=2.770, visual_lag_wall_p95=3.517, committed_lag_p50=2.770, committed_lag_p95=3.517,
         provisional_wer_pct=None, provisional_cer_pct=None, committed_wer_pct=3.28, enc_rtf_total=0.2353,
         enc_rtf_committed=0.2353, enc_rtf_provisional=None, chunk_commit_mean=287.7, chunk_commit_p95=364.1,
         chunk_prov_mean=None, chunk_prov_p95=None, boundary_mean=341.4, boundary_p95=390.7, boundary_max=1712.8,
         flags_main6=0, flags_extra4=None, source="C: PROVISIONAL_DISPLAY_REPORT.md; results/provisional_display_provisional_display_summary.json",
         note="raw includes one 1673.8 ms host spike; normal_est enc RTF 0.2169, clean chunk 265.0/342.3, boundary 312.2/382.7/427.7"),
    dict(scenario="U24 + M8 (default display-only provisional)", first_visual_text_s_mean=2.225, first_visual_text_s_5long=2.173, first_prov_text_s_mean=2.173,
         visual_lag_wall_p50=1.726, visual_lag_wall_p95=2.349, committed_lag_p50=2.759, committed_lag_p95=3.444,
         provisional_wer_pct=10.58, provisional_cer_pct=6.55, committed_wer_pct=3.28, enc_rtf_total=0.3483,
         enc_rtf_committed=0.2096, enc_rtf_provisional=0.1387, chunk_commit_mean=256.3, chunk_commit_p95=320.2,
         chunk_prov_mean=194.7, chunk_prov_p95=224.3, boundary_mean=471.6, boundary_p95=570.5, boundary_max=604.1,
         flags_main6=0, flags_extra4=0, source="C: PROVISIONAL_DISPLAY_REPORT.md",
         note="prov appears 5/6 clips (empty on 2.10 s clip, not flagged); long-5 prov WER 7.55/3.75; committed text/tokens identical 6/6; 0/54 boundaries >1280 ms"),
    dict(scenario="U24 + U8 (opt-in display-only provisional)", first_visual_text_s_mean=2.174, first_visual_text_s_5long=2.170, first_prov_text_s_mean=2.170,
         visual_lag_wall_p50=1.749, visual_lag_wall_p95=2.479, committed_lag_p50=2.790, committed_lag_p95=3.536,
         provisional_wer_pct=3.65, provisional_cer_pct=1.60, committed_wer_pct=3.28, enc_rtf_total=0.3841,
         enc_rtf_committed=0.2316, enc_rtf_provisional=0.1525, chunk_commit_mean=283.2, chunk_commit_p95=344.8,
         chunk_prov_mean=214.1, chunk_prov_p95=251.3, boundary_mean=521.1, boundary_p95=605.6, boundary_max=2353.1,
         flags_main6=0, flags_extra4=1, source="C: PROVISIONAL_DISPLAY_REPORT.md",
         note="raw includes one contention spike (TV tick 96: visual max 4.294 s, boundary max 2353 ms); normal_est enc RTF 0.3608 (0.218 commit + 0.143 prov), normal boundary 486.5/596.2/660.4, commit normal 266.5/334.7 + prov 200.1/235.3; long-5 prov WER 3.02/1.28; TV 4.27; collapsed clean:1744 (12.45 s, WER 33.3%, zero_run_2 chunk 5 @7.68 s) on extra set"),
    dict(scenario="U24 + M4 (rejected)", provisional_wer_pct=16.06, provisional_cer_pct=11.14, committed_wer_pct=3.28, flags_main6=0, flags_extra4=None,
         source="C: PROVISIONAL_DISPLAY_REPORT.md", note="empty on 2.10 s clip; corrupts clean:1746 etc."),
    dict(scenario="U24 + A0 (rejected)", provisional_wer_pct=51.82, provisional_cer_pct=46.83, committed_wer_pct=3.28, flags_main6=4, flags_extra4=None,
         source="C: PROVISIONAL_DISPLAY_REPORT.md", note="online zero_run_2 at 4/6 clips; hallucinates; enc RTF ~0.130"),
]

# ---------------- SOTA rows ----------------
S = []
def sota(system, params, streaming, stream_config, hardware, ls_clean, ls_other, extra, source_url, source_date, dataset_note, kind):
    S.append(dict(system=system, params=params, kind=kind, streaming=streaming, stream_config_lookahead=stream_config, hardware=hardware,
                  ls_test_clean_wer_pct=ls_clean, ls_test_other_wer_pct=ls_other, other_metrics=extra,
                  source_url=source_url, source_date=source_date, dataset_normalizer_note=dataset_note))

sota("NVIDIA Parakeet-TDT-0.6B-v2", "600M", "offline", "full attention, up to 24 min", "NVIDIA A100-SXM4-80GB; RTFx 3380-3390 (OpenASR avg, bs 64-128)", 1.69, 3.19,
     "OpenASR avg WER 6.05", "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 ; https://arxiv.org/html/2510.06961v4", "card release 2025-05-01; paper v4 2026-03-30",
     "full LibriSpeech test sets; whisper-style normalization (OpenASR)", "offline")
sota("NVIDIA Parakeet-TDT-0.6B-v3", "600M", "offline", "multilingual, full attention", "A100-SXM4-80GB; RTFx 3330 (Eng OpenASR), 1720 (multilingual)", None, None,
     "OpenASR avg WER 6.32; multilingual avg 4.81; tech report arXiv 2509.14128", "https://arxiv.org/html/2510.06961v4 ; https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3", "card 2025-08-14; paper v4 2026-03-30",
     "full sets; LS per-set not listed in paper table", "offline")
sota("NVIDIA Canary-Qwen-2.5B", "2.5B", "offline", "FastConformer + Qwen LLM decoder", "A100-SXM4-80GB; RTFx 418", None, None,
     "OpenASR avg WER 5.63 (best open avg in paper's table)", "https://arxiv.org/html/2510.06961v4", "v4 2026-03-30", "full OpenASR sets; whisper-style normalization", "offline")
sota("NVIDIA Canary-1B-v2", "1B", "offline", "25 languages", "A100-SXM4-80GB; RTFx 749", None, None,
     "OpenASR avg 7.15; multilingual avg 4.60", "https://arxiv.org/html/2510.06961v4", "v4 2026-03-30", "full OpenASR sets", "offline")
sota("icefall Zipformer-M (offline)", "65.6M", "offline", "pruned transducer", "NVIDIA V100 (batch 30x30 s); no CPU RTF", 2.21, 4.79,
     "Zipformer-L 148.4M 2.06/4.63; Zipformer-S 23.3M 2.42/5.73; best L* 2.00/4.38", "https://arxiv.org/abs/2310.11230", "ICLR 2024", "full LibriSpeech; not streaming", "offline")
sota("Whisper large-v2 (Simul-Whisper offline eval)", "~1.55B", "offline", "30 s windows", "GPU PyTorch", 3.79, 7.38,
     "offline in Simul-Whisper's protocol; LocalAgreement streaming 7.91/11.47", "https://arxiv.org/html/2406.10052v1", "2024-06-14", "full LibriSpeech; Whisper normalizer (test-other 7.38 differs from leaderboard values)", "offline")
sota("NVIDIA NeMo cache-aware FastConformer-Hybrid large streaming multi (RNNT)", "114M per HF card", "streaming", "chunk-aware single lookahead: 40 / 240 / 520 ms (Paper Table 3, multi-domain NeMo ASRSET 3.0)", "NVIDIA GPU (NeMo); no CPU RTF published",
     "2.6 (40 ms); 2.5 (240 ms); 2.2 (520 ms)", "6.4 (40 ms); 5.9 (240 ms); 5.4 (520 ms)",
     "Paper param count not restated (HF collection 114M); multi-lookahead RNNT test-other 6.2/5.5/5.2; buffered 2000 ms 9.4/4.8; offline 5.0 test-other; HF multi-lookahead card test-other 7.0 (0 ms)/6.4 (80 ms)/5.7 (480 ms)/5.4 (1040 ms); CTC single-lookahead 40/240/520 ms clean 3.4/3.4/2.6, other 7.9/7.3/6.2; offline same-family transducer-large 1.8/3.8",
     "https://arxiv.org/abs/2312.17279 ; https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi ; https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large", "arXiv v3 2024-05-02; cards accessed 2026-12-18",
     "full LibriSpeech; paper latency = lookahead; 114M params from HF card", "streaming")
sota("NVIDIA Nemotron-Speech-Streaming-En-0.6B", "600M", "streaming", "cache-aware FastConformer-RNNT; chunks 1.12 / 0.56 / 0.16 / 0.08 s ([70,13]/[70,6]/[70,1]/[70,0])",
     "Test hardware V100/A100/A6000/DGX Spark; NeMo 25.11/Riva 2.25; no CPU RTF published",
     "2.32 / 2.46 / 2.56 / 2.80", "4.84 / 5.07 / 5.57 / 6.01",
     "8-dataset OpenASR averages 6.93 / 7.07 / 7.67 / 8.43; w/o PnC; whisper-normalizer 0.1.12; checkpoint updated 2026-03-12",
     "https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b", "accessed 2026-12-18", "full OpenASR evaluation sets (HF leaderboard datasets)", "streaming")
sota("sherpa/icefall streaming Zipformer (multi-dataset Libri+GigaSpeech)", "~65M class (not stated in PR)", "streaming", "greedy 320 ms chunk: 2.43/6.00; 640 ms: 2.26/5.58; simulated streaming",
     "CPU-deployable (sherpa-onnx); RTF not stated for this model; sibling sherpa streaming-zipformer-en-2023-06-26 int8 RTF 0.062 on 7 s wav, 1 thread",
     2.43, 6.00, "320 ms chunk-wise 2.47/6.13; 640 ms chunk-wise 2.33/5.76; modified beam 320 ms 2.40/5.96, 640 ms 2.22/5.50; left context not stated",
     "https://github.com/k2-fsa/icefall/pull/984 ; https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html", "PR 2023-02; docs accessed 2026-12-18",
     "full LibriSpeech; icefall WER convention", "streaming")
sota("icefall streaming Zipformer baseline (Zipformer-M class, LibriSpeech 960 h)", "~65M (Zipformer-M class)", "streaming", "128 left-context frames, chunk 32 frames (~5.12 s left / 1.28 s chunk at 40 ms frames), RC=0",
     "icefall/icefall decoding; no RTF in paper", 3.33, 8.90, "RC-trained model at RC=0: 4.43/9.50; with 32 RC frames 2.80/7.10; LibriNS non-streaming 2.38/5.72; 960 h Libri, 30 epochs",
     "https://arxiv.org/html/2506.14434v1", "ACL 2025 Industry", "full LibriSpeech", "streaming")
sota("Kroko streaming Zipformer2 (Banafo, icefall Zipformer2 medium)", "65.7M", "streaming", "1.28 s chunk, 5.12 s left context per stack, beam 4", "sherpa-onnx PC reference; ESP32-P4 2x400 MHz RISC-V 2/4-bit port: 0.90 s per 1.28 s chunk, word final ~2 s after spoken",
     3.94, 9.17, "ESP32-P4 2/4-bit port: 4.34/10.26; test-clean greedy ablation ~4.0 (PyTorch 4.02, sherpa-onnx 4.03)", "https://arxiv.org/html/2610.38739", "2026", "full LibriSpeech; released int8 ONNX run with sherpa-onnx (beam 4)", "streaming")
sota("Simul-Whisper (Whisper large-v2)", "~1.55B", "streaming", "1.0 s chunk, attention-guided stop + truncation detection", "GPU PyTorch; no CPU RTF",
     3.89, 8.89, "offline in same setup 3.79/7.38; LocalAgreement 7.91/11.47; Medium 3.90/8.12 (offline 3.80/8.50); Small 5.15/11.39 (offline 4.18/8.89); Base 8.07/18.58",
     "https://arxiv.org/html/2406.10052v1", "2024-06-14", "full LibriSpeech; Whisper normalizer", "streaming")
sota("Whisper-Streaming (LocalAgreement)", "Whisper large class", "streaming", "local agreement, self-adaptive latency", "GPU-class Whisper", None, None,
     "3.3 s latency on unsegmented long-form test set; no Libri WER in abstract", "https://arxiv.org/abs/2307.14743", "2023", "latency reference only", "streaming")
sota("Frost CURRENT U24 (Parakeet-TDT-0.6B-v2 int8, stateful KV+conv cache)", "600M (int8)", "streaming",
     "Q=16 (1.28 s), A=24 (1.92 s), L=W=128; window lag p50/p95 2.25/3.05 s; first token 3.41 cont / 4.06 burst",
     "CPU Intel i3-1115G4 2 cores, 2 threads, ORT 1.22 CPU EP; enc RTF 0.156-0.172, e2e 0.165-0.180; ~2.0-2.36 GB RSS; 6.5-8 s load",
     "our subset: 60/30 clean 2.63; 180 clean 2.46", "our subset: 60/30 other 3.13; 180 other 3.31",
     "TV 3.66 (1 clip), Monsoon6 6.38; raw long-40 4.09 -> fallback 2.81; M8 dim display first text 2.17 s, visual lag 1.73/2.35 s, display WER 10.58%",
     "local: docs/GRAPH_OPT_INTEGRATION_REPORT.md; results/stateful_fix_summary.json; results/stateful_harden_summary.json", "2026-12-18",
     "NOT full sets: Libri 60+30 / 180 stride subsets, frost.wer marks kept, no number normalization", "streaming")

# legacy same-data endpoints (Monsoon20)
NATIVE = [
    dict(system="NeMo FastConformer transducer-480 int8, native streaming (Monsoon20)", clips=20, wer_pct=17.85, cer_pct=None, rtf=0.154, first_fed_s_median=1.28, peak_rss_mb=278.4, source="C: results/native_nemotrans480_monsoon20.json"),
    dict(system="Zipformer-EN69 transducer, native streaming (Monsoon20)", clips=20, wer_pct=34.56, cer_pct=None, rtf=0.081, first_fed_s_median=1.44, peak_rss_mb=166.0, source="C: results/native_zipformer69_monsoon20.json"),
    dict(system="Zipformer-small CTC25, native streaming (Monsoon20)", clips=20, wer_pct=35.69, cer_pct=None, rtf=0.0517, first_fed_s_median=0.80, peak_rss_mb=137.4, source="C: results/native_smallctc25_monsoon20.json"),
]

# sanity run
sanity = {}
tvp = HERE / "tv_sanity.json"
if tvp.exists():
    d = json.loads(tvp.read_text(encoding="utf-8"))
    ref = json.loads((ROOT / "results/parakeet06b_v2_local.json").read_text(encoding="utf-8"))["testing_video_text"]
    from frost.wer import wer as fwer, cer as fcer
    fixed = json.loads(Path(os.environ["LOCALAPPDATA"]) .joinpath("Temp/opencode/stateful_fix/fixed_eval_l128.json").read_text(encoding="utf-8"))
    fixed_hyp = fixed["P2_tv_monsoon"]["sets"]["tv"]["utts"][0]["hyp"]
    sanity = {
        "command": "python run_locked.py python experiments/stateful_stream_cli.py testing_video_english_16k.wav --no-realtime --threads 2 --norm utterance --json tv_sanity.json",
        "engine": "current integrated StatefulParakeetSession U24, default graph opts, normalizer=utterance, provisional off",
        "wer_pct": round(fwer(ref, d["text"]) * 100, 2), "cer_pct": round(fcer(ref, d["text"]) * 100, 2),
        "text_identical_to_fixed_L128_committed_tv_hyp": d["text"] == fixed_hyp,
        "n_tokens": d["n_tokens"], "n_chunks": d["n_chunks"], "collapse_flagged": d["collapse_flagged"],
        "text_source": d["text_source"], "load_s": d["load_s"], "enc_rtf": d["enc_rtf"], "e2e_rtf": d["e2e_rtf"],
        "chunk_ms_enc": d["chunk_ms_enc"], "token_lag_s": d["token_lag_s"],
        "timing_usable": False, "timing_caveat": "host under heavy contention from other agents (load 28.7 s, p95 2269 ms); WER/text only is usable",
        "artifact": "T: wave9_bench/tv_sanity.json",
    }

# ---------------- Pareto variants ----------------
PARETO = [
    dict(config="U24 baseline", Q=16, A=24, E=40, wer_clean=2.63, cer_clean=1.10, wer_other=3.13, cer_other=1.08, long27_collapses_total=2, long27_new_collapses=0, enc_rtf=0.2028, trimmed_enc_rtf=0.2028, chunk_mean_ms=237.1, chunk_p95_ms=322.2, window_lag_p50=2.25, window_lag_p95=3.05, first_token_cont_p50=3.46, first_token_burst_p50=4.10, verdict="exact; keep"),
    dict(config="Q16 A20", Q=16, A=20, E=36, wer_clean=2.89, cer_clean=1.20, wer_other=3.95, cer_other=1.74, long27_collapses_total=1, long27_new_collapses=0, enc_rtf=0.2334, trimmed_enc_rtf=0.2263, chunk_mean_ms=272.9, chunk_p95_ms=402.0, window_lag_p50=1.99, window_lag_p95=2.73, first_token_cont_p50=3.16, first_token_burst_p50=4.12, verdict="only non-regressing latency cut; +0.26/+0.82 pp WER (borderline); not adopted"),
    dict(config="Q16 A22", Q=16, A=22, E=38, wer_clean=2.63, cer_clean=1.11, wer_other=3.30, cer_other=1.18, long27_collapses_total=1, long27_new_collapses=1, enc_rtf=0.2890, trimmed_enc_rtf=0.2564, chunk_mean_ms=338.0, chunk_p95_ms=640.1, window_lag_p50=2.09, window_lag_p95=2.89, first_token_cont_p50=3.33, first_token_burst_p50=4.14, verdict="reject (new collapse known:1533)"),
    dict(config="Q12 A24", Q=12, A=24, E=36, wer_clean=2.89, cer_clean=1.16, wer_other=3.79, cer_other=1.41, long27_collapses_total=1, long27_new_collapses=0, enc_rtf=0.3154, trimmed_enc_rtf=0.3084, chunk_mean_ms=282.8, chunk_p95_ms=430.4, window_lag_p50=2.17, window_lag_p95=2.73, first_token_cont_p50=3.16, first_token_burst_p50=3.16, verdict="reject (accuracy + compute; 1790 degraded)"),
    dict(config="Q8 A24", Q=8, A=24, E=32, wer_clean=2.80, cer_clean=0.83, wer_other=3.79, cer_other=1.51, long27_collapses_total=5, long27_new_collapses=3, enc_rtf=0.4278, trimmed_enc_rtf=0.4094, chunk_mean_ms=260.9, chunk_p95_ms=468.3, window_lag_p50=2.09, window_lag_p95=2.49, first_token_cont_p50=2.80, first_token_burst_p50=2.80, verdict="reject (3 new collapses)"),
    dict(config="Q8 A20", Q=8, A=20, E=28, wer_clean=6.22, cer_clean=5.18, wer_other=4.94, cer_other=2.72, long27_collapses_total=5, long27_new_collapses=4, enc_rtf=0.3977, trimmed_enc_rtf=0.3733, chunk_mean_ms=242.5, chunk_p95_ms=402.6, window_lag_p50=1.77, window_lag_p95=2.17, first_token_cont_p50=2.45, first_token_burst_p50=2.77, verdict="reject"),
]
PARETO_SOURCE = "C: docs/LATENCY_SWEEP_REPORT.md; results/latency_sweep_latency_sweep_summary.json"

SOURCES = {
    "local_committed": [
        "docs/COMBINED_STREAMING_SWEEP_REPORT.md", "results/combined_stream_eval_sweep_q16.json", "results/combined_stream_eval_baseline.json",
        "docs/STATEFUL_VALIDATION_REPORT.md", "results/stateful_validate_summary.json", "docs/STATEFUL_FIX_REPORT.md", "results/stateful_fix_summary.json",
        "docs/STATEFUL_HARDEN_REPORT.md", "results/stateful_harden_summary.json", "docs/LATENCY_SWEEP_REPORT.md", "results/latency_sweep_latency_sweep_summary.json",
        "results/latency_sweep_libri180_results.json", "docs/INFERENCE_ENG_REPORT.md", "results/inference_eng_summary.json",
        "docs/GRAPH_OPTIMIZATION_REPORT.md", "docs/GRAPH_OPT_INTEGRATION_REPORT.md", "results/graph_opt_table.json",
        "docs/PROVISIONAL_DISPLAY_REPORT.md", "results/provisional_display_provisional_display_summary.json",
        "docs/STRUCTURAL_LAYOUT_REPORT.md", "docs/FORMATTING_VIEW_REPORT.md", "results/libri_bench_direct.json", "results/libri_bench_session_wave7.json",
        "results/parakeet06b_v2_local.json", "results/parakeet06b_session_monsoon.json", "results/native_nemotrans480_monsoon20.json",
        "results/native_zipformer69_monsoon20.json", "results/native_smallctc25_monsoon20.json",
    ],
    "temp_referenced": [
        "graph_opt/integration_verify_libri90.json", "graph_opt/integration_verify_long.json", "graph_opt/integration_verify_parity.json",
        "graph_opt/integration_timing_mem.json", "graph_opt/table.json", "frost_integration/cli_smoke.json", "frost_integration/live_smoke.json",
        "stateful_fix/fixed_eval_l128.json",
    ],
    "web": [
        {"name": "Open ASR Leaderboard space", "url": "https://huggingface.co/spaces/hf-audio/open_asr_leaderboard", "date": "accessed 2026-12-18"},
        {"name": "ASR Leaderboard paper (arXiv:2510.06961v4)", "url": "https://arxiv.org/html/2510.06961v4", "date": "v4 2026-03-30"},
        {"name": "Parakeet-TDT-0.6B-v2 card", "url": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2", "date": "release 2025-05-01"},
        {"name": "Parakeet-TDT-0.6B-v3 card / report", "url": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 ; https://arxiv.org/abs/2509.14128", "date": "card 2025-08-14"},
        {"name": "NeMo cache-aware streaming FastConformer-Hybrid large streaming multi (114M)", "url": "https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi", "date": "accessed 2026-12-18"},
        {"name": "NeMo FastConformer-Transducer Large (offline)", "url": "https://huggingface.co/nvidia/stt_en_fastconformer_transducer_large", "date": "accessed 2026-12-18"},
        {"name": "Stateful Conformer with Cache-based Inference (arXiv:2312.17279v3)", "url": "https://arxiv.org/abs/2312.17279", "date": "v3 2024-05-02"},
        {"name": "Nemotron-Speech-Streaming-En-0.6B card", "url": "https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b", "date": "checkpoint updated 2026-03-12"},
        {"name": "icefall PR #984 streaming Zipformer multi-dataset", "url": "https://github.com/k2-fsa/icefall/pull/984", "date": "PR 2023-02"},
        {"name": "Unifying Streaming and Non-streaming Zipformer-based ASR (arXiv:2506.14434v1)", "url": "https://arxiv.org/html/2506.14434v1", "date": "ACL 2025 Industry"},
        {"name": "Zipformer (arXiv:2310.11230, ICLR 2024)", "url": "https://arxiv.org/abs/2310.11230", "date": "ICLR 2024"},
        {"name": "Kroko: 65.7M streaming Zipformer2 on ESP32-P4 (arXiv:2610.38739)", "url": "https://arxiv.org/html/2610.38739", "date": "2026"},
        {"name": "Simul-Whisper (arXiv:2406.10052v1)", "url": "https://arxiv.org/html/2406.10052v1", "date": "2024-06-14"},
        {"name": "Whisper-Streaming (arXiv:2307.14743)", "url": "https://arxiv.org/abs/2307.14743", "date": "2023"},
        {"name": "sherpa-onnx streaming Zipformer docs", "url": "https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html", "date": "accessed 2026-12-18"},
    ],
}

CAVEATS = [
    "Small subsets: Libri 60+30 (90 clips, 1748 words), Libri 180 (180 clips, 3372 words, only 3 clean clips overlap), TV (1 clip, 164 words, 1 word=0.61 pp), Monsoon6 (6 clips, 94 words), long-27/40 (27/40 clips).",
    "Normalizer frost.wer: NFKC, lowercase, punctuation->space, combining marks kept; no number or filler normalization. External numbers use whisper-style normalization on full 2620-utterance test sets. Libri refs spell numbers while Parakeet outputs digits, inflating Frost CER.",
    "Primary accuracy numbers use whole-utterance (non-causal) pop-norm mel. Live default is causal running Welford, validated pre-fix only (U24 Libri 60+30 WER unchanged 2.63/2.97-pre-fix; CER +0.05/-0.03; TV +1.22 pp; Monsoon6 unchanged) and not re-tested on L128+graph-opt.",
    "Provisional M8/U8 numbers are display-only prototype simulation on 6 clips (75.81 s, 100 ms ticks); not committed transcripts; integrated path (4f3f4e4) verified for contract/identity in smoke, no committed WER/lag/RTF table. M8 display WER 10.58% (empty on 2.10 s clip, not flagged); U8 3.65% but 1/10 long-clip collapse (clean:1744). Provisional disabled under utterance normalizer.",
    "Timings from a shared 8 GB i3-1115G4 under heavy_eval.lock with other agents; spikes 1-4 s; build 5-29 s; absolute RTF/chunk ms vary 20-40% between windows. Quiet-window enc RTF 0.156 vs integration-run 0.172. This wave's TV sanity run was under heavy contention (enc RTF 0.52, load 28.7 s) and is used only for text identity.",
    "Post-graph-opt committed evals cover Libri 60+30 and long-27 (+ smoke); Libri 180 and Monsoon6 WER/RTF carried from fixed pre-graph-opt U24 by bit-exact identity; TV WER confirmed by re-run; post-graph-opt TV/Monsoon6 timing unmeasured.",
    "Long-clip collapse rate 1/40 = 2.5% (95% CI 0.4-12.9%), 2/47 = 4.3% incl. known; detector calibrated on 2 positives / 99 negatives; fallback ~0.10 RTF at finish; live running-norm smoke did not collapse the two known clips so fallback path only unit-tested there. 30-min soak not run.",
    "CPU-only ORT 1.22.0; no GPU/OpenVINO/oneDNN EP tested. External GPU RTFx not comparable to CPU RTF. Steady RSS 2.0-2.36 GB, transient peak 2.55-2.75 GB, 6.5-8 s load.",
    "TV reference is frozen sherpa offline decode (not human-corrected), so sherpa direct scores 0.00 by construction.",
    "External model cards/leaderboards evolve; numbers captured 2026-12-18 from URLs in sources. Simul-Whisper offline large-v2 test-other 7.38 differs from leaderboard values due to their protocol.",
]

RESULT = {
    "meta": META, "sets": SETS, "accuracy": A, "robustness_fallback": ROBUST, "robustness_meta": ROBUST_META,
    "performance": P, "latency": LAT, "memory_startup": MEMORY, "provisional_display": PROV,
    "pareto_variants": PARETO, "pareto_source": PARETO_SOURCE, "sota": S, "native_legacy_monsoon20": NATIVE,
    "sanity_tv_current": sanity, "sources": SOURCES, "caveats": CAVEATS,
}

(HERE / "results.json").write_text(json.dumps(RESULT, indent=1, ensure_ascii=False), encoding="utf-8")

def write_csv(name, rows, fields):
    with open(HERE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

# accuracy.csv (add set metadata)
acc_rows = []
for r in A:
    m = SETS.get(r["set"], {})
    rr = dict(r)
    rr.update({"set_clips": m.get("clips"), "set_audio_s": m.get("audio_s"), "set_ref_words": m.get("ref_words"), "set_note": m.get("notes", "")})
    acc_rows.append(rr)
write_csv("accuracy.csv", acc_rows, ["set", "set_clips", "set_audio_s", "set_ref_words", "system", "status",
                                     "wer_clean_pct", "cer_clean_pct", "wer_other_pct", "cer_other_pct", "wer_pct", "cer_pct",
                                     "enc_rtf", "e2e_rtf", "chunk_mean_ms", "chunk_p95_ms", "source", "note", "set_note"])
write_csv("robustness.csv", ROBUST, ["group", "clips", "audio_s", "flagged", "fallback_rate_pct", "raw_wer", "raw_cer", "whole_wer", "whole_cer",
                                      "fallback_wer", "fallback_cer", "extra_compute_s", "extra_rtf_over_all_audio", "overhead_pct_stream_compute", "source"])
write_csv("performance.csv", P, ["set", "run", "enc_rtf", "e2e_rtf", "chunk_enc_ms_mean", "chunk_enc_ms_p50", "chunk_enc_ms_p95", "chunk_enc_ms_max",
                                 "dec_ms_mean", "py_ms_mean", "build_session_s", "source", "note"])
write_csv("provisional.csv", PROV, ["scenario", "first_visual_text_s_mean", "first_visual_text_s_5long", "first_prov_text_s_mean",
                                     "visual_lag_wall_p50", "visual_lag_wall_p95", "committed_lag_p50", "committed_lag_p95",
                                     "provisional_wer_pct", "provisional_cer_pct", "committed_wer_pct", "enc_rtf_total", "enc_rtf_committed",
                                     "enc_rtf_provisional", "chunk_commit_mean", "chunk_commit_p95", "chunk_prov_mean", "chunk_prov_p95",
                                     "boundary_mean", "boundary_p95", "boundary_max", "flags_main6", "flags_extra4", "source", "note"])
write_csv("pareto.csv", PARETO, ["config", "Q", "A", "E", "wer_clean", "cer_clean", "wer_other", "cer_other", "long27_collapses_total",
                                  "long27_new_collapses", "enc_rtf", "trimmed_enc_rtf", "chunk_mean_ms", "chunk_p95_ms", "window_lag_p50",
                                  "window_lag_p95", "first_token_cont_p50", "first_token_burst_p50", "verdict"])
write_csv("sota.csv", S, ["system", "params", "kind", "streaming", "stream_config_lookahead", "hardware", "ls_test_clean_wer_pct",
                          "ls_test_other_wer_pct", "other_metrics", "source_url", "source_date", "dataset_normalizer_note"])
write_csv("native_legacy_monsoon20.csv", NATIVE, ["system", "clips", "wer_pct", "cer_pct", "rtf", "first_fed_s_median", "peak_rss_mb", "source"])
print("wrote results.json, accuracy.csv, robustness.csv, performance.csv, provisional.csv, pareto.csv, sota.csv, native_legacy_monsoon20.csv")
print("sanity:", {k: sanity.get(k) for k in ("wer_pct", "cer_pct", "text_identical_to_fixed_L128_committed_tv_hyp", "enc_rtf", "load_s")})
