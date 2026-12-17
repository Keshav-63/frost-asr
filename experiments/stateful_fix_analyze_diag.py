import json
from pathlib import Path
SV = Path(__file__).resolve().parent
d = json.load(open(SV / "diag_rootcause.json", encoding="utf-8"))
A = d["A_frames"]
for k, v in A.items():
    print("==", k, "T", v["T"], "chunks", v["n_chunks"], "tokens", v["stream_tokens"], "last_tok", v["last_token_frame"])
    print("   chunk_tokens", v["chunk_tokens"])
    print("   chunk cos_mean :", [c["cos_mean"] for c in v["chunk_agg"]])
    print("   chunk cos_min  :", [c["cos_min"] for c in v["chunk_agg"]])
    print("   chunk maxabs   :", [c["maxabs_max"] for c in v["chunk_agg"]])
    print("   pos cos_mean   :", {p: x["cos_mean"] for p, x in v["pos_agg"].items()})
C = d["C_kv_slice"]
print("\n== C TV")
for k, v in C.items():
    if k.startswith("tv_"):
        print(k, {x: v[x] for x in ("n_chunks", "n_tokens", "wer", "cer", "enc_s", "enc_rtf", "e2e_rtf", "chunk_ms_mean", "chunk_ms_p50", "chunk_ms_p95", "chunk_ms_max")})
print("== D tail", d["D_tail"].keys())
for k, v in d["D_tail"].items():
    print(k, {x: v[x] for x in ("n_tokens", "wer", "chunk_tokens", "last_chunk_E", "last_chunk_core", "cos_last16_mean")})
