import json, sys
from pathlib import Path
SV = Path(__file__).resolve().parent
d = json.load(open(SV / "task2_causal_norm.json", encoding="utf-8"))
for key in ("U24", "U16"):
    if key not in d["configs"]:
        continue
    for ds in ("libri", "tvmonsoon"):
        if ds not in d["configs"][key]:
            continue
        print(f"== {key} {ds}")
        for mode, r in d["configs"][key][ds].items():
            if ds == "libri":
                c = r["sets"]["test-clean"]["summary"]; o = r["sets"]["test-other"]["summary"]
                print(f"  {mode:12s} clean WER {c['wer']*100:.2f} CER {c['cer']*100:.2f} | other WER {o['wer']*100:.2f} CER {o['cer']*100:.2f} | enc_rtf {c['enc_rtf']:.3f}/{o['enc_rtf']:.3f} chunks {c['n_chunks']}/{o['n_chunks']}")
            else:
                tv = r["sets"]["tv"]["summary"]; mo = r["sets"]["monsoon6"]["summary"]
                print(f"  {mode:12s} TV WER {tv['wer']*100:.2f} CER {tv['cer']*100:.2f} enc_rtf {tv['enc_rtf']:.3f} | Mons WER {mo['wer']*100:.2f} CER {mo['cer']*100:.2f} enc_rtf {mo['enc_rtf']:.3f}")
