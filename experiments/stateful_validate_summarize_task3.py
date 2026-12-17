import json
from pathlib import Path
SV = Path(__file__).resolve().parent
d = json.load(open(SV / "task3_latency.json", encoding="utf-8"))
print("selected libri:", [(r["set"], r["idx"], round(r["dur_s"], 2)) for r in d["selected_libri"]])
print("tv:", d["tv"], "segment:", d["tv_segment"])
for key, ck in d["configs"].items():
    print("==", key)
    for r in ck["runs"]:
        ft = r["first_token"]
        print(f"  {r['name']:22s} dur {r['dur_s']:6.2f} chunks {r['n_chunks']:2d} tok {r['n_tokens']:3d} enc ms {r['enc_ms']['mean']:.1f}/{r['enc_ms']['p95']:.1f} dec ms {r['dec_ms']['mean']:.1f} wall ms {r['chunk_wall_ms']['mean']:.1f}/{r['chunk_wall_ms']['p95']:.1f} e2e_rtf {r['end2end_rtf']:.3f} wall_rtf {r['chunk_wall_rtf']:.3f}")
        print(f"      lag_window {r['token_lag_window_s']['p50']:.2f}/{r['token_lag_window_s']['p95']:.2f} lag_cont {r['token_lag_cont_s']['p50']:.2f}/{r['token_lag_cont_s']['p95']:.2f} lag_burst {r['token_lag_burst_s']['p50']:.2f}/{r['token_lag_burst_s']['p95']:.2f} lag_avail {r['token_lag_avail_s']['p50']:.2f}/{r['token_lag_avail_s']['p95']:.2f} backlog {r['max_backlog_s']} firsttok burst/cont {ft['first_token_latency_burst_s']:.2f}/{ft['first_token_latency_cont_s']:.2f} window {ft['first_token_latency_window_s']}")
    a = ck.get("libri_agg")
    if a:
        print("  AGG", {k: a[k] for k in ("n_utts", "audio_s", "n_chunks", "n_tokens", "e2e_rtf", "chunk_wall_rtf")})
        for k in ("enc_ms", "dec_ms", "chunk_wall_ms", "token_lag_window_s", "token_lag_cont_s", "token_lag_burst_s", "token_lag_avail_s"):
            print("   ", k, a[k])
