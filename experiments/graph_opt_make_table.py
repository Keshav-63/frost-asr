"""Build table.json (consolidated JSON table) from measured artifacts."""
import json, io
from pathlib import Path
G = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\graph_opt")
def L(p): return json.load(io.open(G / p, encoding="utf-8"))

bf = L("bench_final.json"); bs = L("bench_seq.json"); kvab = L("bench_kv_ab.json")
vh = L("verify_hashes.json")
el_base = L("eval_libri90_base_quiet.json")["configs"]["baseline"]
el_combo = L("eval_libri90_pinned.json")["configs"]["combo"]
elo_base = L("eval_long_base_quiet.json")["configs"]["baseline"]
elo_combo = L("eval_long_pinned.json")["configs"]["combo"]

def runs(d, label):
    out = []
    for r in d["runs"][label]:
        s = r.get("stats", r)
        out.append({"mean": s["mean"], "median": s["median"], "min": s["min"], "p95": s["p95"]})
    return out

base_final = runs(bf, "baseline"); combo_final = runs(bf, "combo")
base_seq = runs(bs, "baseline")

def avg(xs): return round(sum(xs) / len(xs), 2)

table = {
  "note": "Steady-state chunk: E=T_new=40, past=128, T_total=168, threads=2, inter=1, ORT_ENABLE_ALL, arena=on, sequential, in-memory patched encoder; sess.run timing only unless stated. Host shared/fluctuating (load drift caveat); paired/interleaved baseline blocks given where possible.",
  "steady_chunk_ms": {
    "baseline_bench_final_blocks": base_final, "baseline_bench_final_avg": avg([r["mean"] for r in base_final]),
    "combo_bench_final_blocks": combo_final, "combo_bench_final_avg": avg([r["mean"] for r in combo_final]),
    "baseline_bench_seq_blocks": base_seq, "baseline_bench_seq_avg": avg([r["mean"] for r in base_seq]),
    "linpos_bench_seq": runs(bs, "linpos")[0], "nomask_bench_seq": runs(bs, "nomask")[0],
    "dw_exact_intconv_bench_seq": runs(bs, "dw_exact_intconv")[0],
    "combo_exact_bench_seq": runs(bs, "combo_exact")[0],
    "kv_bench_seq": runs(bs, "kv")[0], "combo_exact_kv_bench_seq": runs(bs, "combo_exact_kv")[0],
    "dw_fp32_conv_bench_seq": runs(bs, "dw_fp32_conv")[0], "dw_exact_shift_bench_seq": runs(bs, "dw_exact_shift")[0],
    "linpos_bench_final": runs(bf, "linpos")[0], "dw_exact_bench_final": runs(bf, "dw_exact")[0], "nomask_bench_final": runs(bf, "nomask")[0],
    "kv_ab_combo_exact": [r["mean"] for r in kvab["runs"]["combo_exact"]], "kv_ab_combo_exact_kv": [r["mean"] for r in kvab["runs"]["combo_exact_kv"]],
    "kv_ab_kv": [r["mean"] for r in kvab["runs"]["kv"]], "kv_ab_baseline": [r["mean"] for r in kvab["runs"]["baseline"]],
  },
  "end_to_end": {
    "libri90": {
      "audio_s": el_base["summary"]["all"]["audio_s"], "n_chunks": el_base["summary"]["all"]["n_chunks"], "n_tokens": el_base["summary"]["all"]["n_tokens"],
      "baseline": {"enc_s": el_base["summary"]["all"]["enc_s"], "enc_rtf": el_base["summary"]["all"]["enc_rtf"], "e2e_rtf": el_base["summary"]["all"]["e2e_rtf"],
                   "chunk_ms": {k: el_base["summary"]["all"]["enc_ms"][k] for k in ("mean", "p50", "p95", "max")}, "py_ms": el_base["summary"]["all"]["py_ms"]["mean"],
                   "wer_clean": el_base["summary"]["test-clean"]["wer"], "cer_clean": el_base["summary"]["test-clean"]["cer"],
                   "wer_other": el_base["summary"]["test-other"]["wer"], "cer_other": el_base["summary"]["test-other"]["cer"],
                   "transcripts_identical_vs_stored": el_base["vs_stored_u24"]["n_diff"] == 0, "n_diff": el_base["vs_stored_u24"]["n_diff"], "n": 90},
      "combo_exact": {"enc_s": el_combo["summary"]["all"]["enc_s"], "enc_rtf": el_combo["summary"]["all"]["enc_rtf"], "e2e_rtf": el_combo["summary"]["all"]["e2e_rtf"],
                      "chunk_ms": {k: el_combo["summary"]["all"]["enc_ms"][k] for k in ("mean", "p50", "p95", "max")}, "py_ms": el_combo["summary"]["all"]["py_ms"]["mean"],
                      "wer_clean": el_combo["summary"]["test-clean"]["wer"], "cer_clean": el_combo["summary"]["test-clean"]["cer"],
                      "wer_other": el_combo["summary"]["test-other"]["wer"], "cer_other": el_combo["summary"]["test-other"]["cer"],
                      "transcripts_identical_vs_stored": el_combo["vs_stored_u24"]["n_diff"] == 0, "n_diff": el_combo["vs_stored_u24"]["n_diff"], "n": 90,
                      "linpos_prefix_ms_per_chunk": el_combo.get("prefix_ms_per_chunk"), "linpos_prefix_total_ms": el_combo.get("linpos_prefix_compute_ms_total"),
                      "linpos_cache_mb": el_combo.get("linpos_cache_bytes_mb"), "linpos_cache_pinned": el_combo.get("linpos_cache_pinned"),
                      "kv_slice_ms_per_chunk": el_combo.get("kv_ms_per_chunk")},
      "enc_rtf_saving_abs": round(el_base["summary"]["all"]["enc_rtf"] - el_combo["summary"]["all"]["enc_rtf"], 4),
      "enc_rtf_saving_rel_pct": round(100 * (1 - el_combo["summary"]["all"]["enc_rtf"] / el_base["summary"]["all"]["enc_rtf"]), 1),
      "e2e_rtf_saving_rel_pct": round(100 * (1 - el_combo["summary"]["all"]["e2e_rtf"] / el_base["summary"]["all"]["e2e_rtf"]), 1),
    },
    "long27": {
      "audio_s": elo_base["summary"]["all"]["audio_s"], "n_chunks": elo_base["summary"]["all"]["n_chunks"], "n_tokens": elo_base["summary"]["all"]["n_tokens"],
      "baseline": {"enc_s": elo_base["summary"]["all"]["enc_s"], "enc_rtf": elo_base["summary"]["all"]["enc_rtf"], "e2e_rtf": elo_base["summary"]["all"]["e2e_rtf"],
                   "chunk_ms": {k: elo_base["summary"]["all"]["enc_ms"][k] for k in ("mean", "p50", "p95", "max")}, "py_ms": elo_base["summary"]["all"]["py_ms"]["mean"],
                   "transcripts_identical_vs_stored": elo_base["vs_stored_u24"]["n_diff"] == 0, "n_diff": elo_base["vs_stored_u24"]["n_diff"], "n": 27},
      "combo_exact": {"enc_s": elo_combo["summary"]["all"]["enc_s"], "enc_rtf": elo_combo["summary"]["all"]["enc_rtf"], "e2e_rtf": elo_combo["summary"]["all"]["e2e_rtf"],
                      "chunk_ms": {k: elo_combo["summary"]["all"]["enc_ms"][k] for k in ("mean", "p50", "p95", "max")}, "py_ms": elo_combo["summary"]["all"]["py_ms"]["mean"],
                      "transcripts_identical_vs_stored": elo_combo["vs_stored_u24"]["n_diff"] == 0, "n_diff": elo_combo["vs_stored_u24"]["n_diff"], "n": 27,
                      "linpos_prefix_ms_per_chunk": elo_combo.get("prefix_ms_per_chunk"), "linpos_prefix_total_ms": elo_combo.get("linpos_prefix_compute_ms_total"),
                      "linpos_cache_mb": elo_combo.get("linpos_cache_bytes_mb"), "linpos_cache_pinned": elo_combo.get("linpos_cache_pinned"),
                      "kv_slice_ms_per_chunk": elo_combo.get("kv_ms_per_chunk")},
      "enc_rtf_saving_abs": round(elo_base["summary"]["all"]["enc_rtf"] - elo_combo["summary"]["all"]["enc_rtf"], 4),
      "enc_rtf_saving_rel_pct": round(100 * (1 - elo_combo["summary"]["all"]["enc_rtf"] / elo_base["summary"]["all"]["enc_rtf"]), 1),
      "e2e_rtf_saving_rel_pct": round(100 * (1 - elo_combo["summary"]["all"]["e2e_rtf"] / elo_base["summary"]["all"]["e2e_rtf"]), 1),
    },
  },
  "optimizations": [
    {"id": "1_linear_pos_cache", "variant": "linpos",
     "chunk_ms_baseline": "328.1-353.3 (paired neighbours); 278.3 in early quiet window", "chunk_ms_variant": "275.7 (bench_seq), 308.7 (bench_final, vs 353.3), 251.7 (quiet smoke)",
     "delta_ms_range": [-56.1, -26.6], "speedup_range": [1.11, 1.20],
     "outputs": "bit-identical: all 74 outputs, 15/15 chunk geometries (T_total 40..168, ramp/tail), sha256 match; max_abs_diff=0.0; cos=1.0",
     "transcript_wer": "identical in combo end-to-end: 90/90 Libri 60+30, 27/27 long-27",
     "complexity": "medium: +24 graph inputs linear_pos_k [1,T_rel,1024]; tiny prefix ORT session computes 24 cached tensors per T_total (~33ms at T=168 once; 25MB weights + 41MB pos buffer session, buffer trimmable to 4MB for T<=512); bounded cache = 9 pinned ramp/steady T_total values + LRU(2) tails = 183MB pinned, measured 217-240MB total; amortized prefix cost 5.1ms/chunk (Libri90) / 7.4ms/chunk (long-27) included in timing; model shrinks 65.5MB (pos buffer + 24 linear_pos weights removed)"},
    {"id": "2_depthwise_exact_intconv", "variant": "dw:exact_intconv",
     "chunk_ms_baseline": "324.3-344.5 (paired neighbours)", "chunk_ms_variant": "253.5 (bench_seq), 283.1 (bench_final vs 344.5), 239.1 (smoke vs 301.3)",
     "delta_ms_range": [-82.0, -61.4], "speedup_range": [1.25, 1.34],
     "outputs": "bit-identical: all 74 outputs, 15/15 geometries, sha256 match; max_abs_diff=0.0; cos=1.0 (exact integer accumulation in fp32: |sum|<=585225<2^24)",
     "transcript_wer": "identical in combo end-to-end: 90/90, 27/27",
     "complexity": "low: pure graph rewrite per layer (keep Pad+DQL, add Cast/Sub->float Conv(group=1024,k=9,w_adj integer floats,no bias)->Mul(scale_x*w_scale)->Add(bias3)); +0.6MB weights; no interface change; depthwise kernel 64-92ms/run profiled -> 4.0ms/run profiled (24 layers)"},
    {"id": "2b_depthwise_fp32_conv", "variant": "dw:fp32_conv",
     "chunk_ms_baseline": "324.3", "chunk_ms_variant": "255.3", "delta_ms_range": [-69.0], "speedup_range": [1.27],
     "outputs": "NOT exact: 70/74 outputs differ on random steady feed; final outputs max_abs 0.0532, cos 0.98793; conv_state_next cos 0.998-0.9999 (activation quantization removed)",
     "transcript_wer": "not evaluated (rejected: no faster than exact_intconv, loses exactness)",
     "complexity": "low: dequantized float weights + Conv(group=1024,k=9,pads=[0,4]) on conv_in; removes DQL/Pad chain"},
    {"id": "2c_depthwise_exact_shift", "variant": "dw:exact_shift",
     "chunk_ms_baseline": "324.3 (301.3 smoke)", "chunk_ms_variant": "261.5 (282.1 smoke)", "delta_ms_range": [-62.8, -19.1], "speedup_range": [1.07, 1.24],
     "outputs": "bit-identical: 74/74 outputs, 15/15 geometries, max_abs_diff=0.0", "transcript_wer": "identical by construction",
     "complexity": "medium fallback: 9 Slice+Mul+Add taps per layer (+~650 nodes); slower than exact_intconv by ~8-40ms"},
    {"id": "4_attention_mask_where_removal", "variant": "nomask",
     "chunk_ms_baseline": "328.1-344.5", "chunk_ms_variant": "329.2 (bench_seq), 353.3 (bench_final), 273.1 (smoke vs 278.3)",
     "delta_ms_range": [-6.2, 0.0], "speedup_range": [1.0, 1.02],
     "outputs": "bit-identical: 74/74 outputs, 15/15 geometries, max_abs_diff=0.0 (Where(False,-inf,x)=x; mask all-False for U24: L=W=128,chunk_full,hide_lookahead_keys=False)",
     "transcript_wer": "identical in combo end-to-end: 90/90, 27/27",
     "complexity": "low code (rewire Softmax->Div_out, MatMul_2->Softmax_out; prunes Where/Where_1/Cast_1/Cast_2 per layer), but only valid when attn_mask is guaranteed all-False (U24 default; NOT for L<W, hide_lookahead_keys=True, sliding mode)"},
    {"id": "3_kv_bounded_output", "variant": "kv / combo_exact+kv",
     "chunk_ms_baseline": "324.3 (kv alone), 224.2 (combo_exact)", "chunk_ms_variant": "336.9 (kv alone), 234.4 (combo+kv); ABBA combo avg 251.5 vs +kv 265.3",
     "delta_ms_range": [10.2, 13.8], "speedup_range": [0.92, 0.96],
     "outputs": "bit-identical bounded KV: 48/48 KV outputs hash-equal baseline last-keep slice on 15/15 geometries (keep=min(W,cache_len+core), shape [1,8,128,keep]/[1,8,keep,128]); all non-KV outputs identical; steady KV output bytes 33.03->25.17MB (-23.8%), total outputs 33.59->25.73MB (-23.4%)",
     "transcript_wer": "identical by construction (exact outputs); e2e not run (slower enc)",
     "complexity": "medium: +1 input core_keep; 48 dynamic-bound Slice nodes after attention concat; runner feeds core and assigns bounded outputs directly (no Python slice/ascontiguousarray copy: removes measured 1.8-4.3ms/chunk Python KV cost) but ORT adds +10-14ms/chunk -> net negative, not recommended for speed"},
    {"id": "combined_exact", "variant": "linpos+nomask+dw:exact_intconv",
     "chunk_ms_baseline": "avg 324.3 (bench_seq), avg 339.6 range 303.2-357.5 (bench_final)", "chunk_ms_variant": "avg 240.1 (bench_final), 224.2 (bench_seq), 225-246 range",
     "delta_ms_range": [-111.2, -68.9], "speedup_range": [1.23, 1.50],
     "outputs": "bit-identical: 74/74 outputs (KV unchanged full-T_total contract) on 15/15 geometries incl. tail partial chunks; sha256 equal", "transcript_wer": "90/90 Libri 60+30 identical (WER/CER identical: clean 2.63/1.10, other 3.13/1.08); 27/27 long-27 identical; 536/341 chunks; tokens identical",
     "complexity": "linpos medium + dw low + nomask low; session create 2.8-3.8s, build 8-14s, model bytes 586.7MB vs 652.2MB; enc RTF quiet window 0.2176->0.1563 Libri 90 (-28.2%), 0.2551->0.1678 long-27 (-34.2%)"},
  ],
  "profile_combo_top_ops_ms_over_7_runs": {
    "DynamicQuantizeMatMul_FFN": 585.3, "ConvInteger_pointwise1": 90.66, "Transpose_3": 65.2,
    "MatMul_relpos_scores": 58.65, "ConvInteger_pointwise2": 51.44, "ConvInteger_pre_encode_conv2": 44.84,
    "gopt_dw_conv_exact_24_layers": 28.29, "note": "7 runs (2 warmup + 5 timed), profiled session slower than real; linear_pos MatMulIntegerToFloat (262.84/7 runs previously) and self-attn Where/Cast are gone"
  }
}
(G / "table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
print("wrote table.json", (G / "table.json").stat().st_size)
print("libri90:", table["end_to_end"]["libri90"]["enc_rtf_saving_abs"], table["end_to_end"]["libri90"]["enc_rtf_saving_rel_pct"], "%")
print("long27:", table["end_to_end"]["long27"]["enc_rtf_saving_abs"], table["end_to_end"]["long27"]["enc_rtf_saving_rel_pct"], "%")

