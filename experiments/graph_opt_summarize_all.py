import json, io
from pathlib import Path
G = Path(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\graph_opt")
def L(p): return json.load(io.open(G / p, encoding="utf-8"))
for fn in ["eval_libri90_base_quiet.json", "eval_libri90_pinned.json", "eval_long_base_quiet.json", "eval_long_pinned.json", "eval_libri90.json", "eval_long_lru10.json"]:
    r = L(fn); cname = list(r["configs"].keys())[0]; c = r["configs"][cname]
    if "error" in c: print(fn, "ERROR", c["error"]); continue
    s = c["summary"]["all"]
    print(fn, "| cfg", cname, "| enc_s", s["enc_s"], "| audio_s", s["audio_s"], "| enc_rtf", s["enc_rtf"], "| e2e_rtf", s["e2e_rtf"],
          "| chunk mean/p50/p95", s["enc_ms"]["mean"], s["enc_ms"]["p50"], s["enc_ms"]["p95"], "| py_ms", s["py_ms"]["mean"], "| dec_ms", s["dec_ms"]["mean"],
          "| nchunks", s["n_chunks"], "| ntok", s["n_tokens"], "| diffs", c["vs_stored_u24"]["n_diff"], "/", c["vs_stored_u24"]["n"])
    print("    prefix_ms/chunk", c.get("prefix_ms_per_chunk"), "pref_total_ms", c.get("linpos_prefix_compute_ms_total"), "kv_ms/chunk", c.get("kv_ms_per_chunk"),
          "cacheMB", c.get("linpos_cache_bytes_mb"), "pinned", c.get("linpos_cache_pinned"), "hits/misses", c.get("linpos_cache_hits_misses"), "evict", c.get("linpos_cache_evictions"))
    for k, sub in c["summary"].items():
        if k == "all" or "wer" not in sub: continue
        print(f"    {k}: n={sub['n']} wer={sub['wer']} cer={sub['cer']} enc_rtf={sub['enc_rtf']} chunk_mean={sub['enc_ms']['mean']} p95={sub['enc_ms']['p95']}")
