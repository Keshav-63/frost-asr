import json, os, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode" / "combined_stream"


def show(path, title):
    if not path.exists():
        print(f"--- {title}: MISSING {path}")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {title} ({path.name}) mode={d.get('mode')} threads={d.get('threads')} build={d.get('build')}")
    for k, v in d.get("configs", {}).items():
        cfg = v["config"]
        for s in ("test-clean", "test-other"):
            sm = v["sets"][s]["summary"]
            print(f"  {k:8s} {cfg['label']:28s} {s:10s} WER {sm['wer']:.4f} CER {sm['cer']:.4f} "
                  f"enc_rtf {sm['enc_rtf']:.4f} e2e_rtf {sm['end2end_rtf']:.4f} "
                  f"chunk_ms {sm['chunk_s_mean_ms']}/{sm['chunk_s_p50_ms']}/{sm['chunk_s_p95_ms']}/{sm['chunk_s_max_ms']} "
                  f"chunks {sm['n_chunks']} audio_s {sm['audio_s']} enc_s {sm['enc_s']} dec_s {sm['dec_s']} "
                  f"parity {sm['parity_first_utt']}")
        print()


def show_baseline(path):
    if not path.exists():
        print(f"--- baseline MISSING {path}")
        return
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== baseline ({path.name})")
    for kind, sets in d.get("variants", {}).items():
        for s in ("test-clean", "test-other"):
            sm = sets[s]["summary"]
            print(f"  {kind:10s} {s:10s} WER {sm['wer']:.4f} CER {sm['cer']:.4f} enc_rtf {sm['enc_rtf']:.4f} "
                  f"e2e_rtf {sm['end2end_rtf']:.4f} frames {sm['frames']}")


if __name__ == "__main__":
    show(OUT / "eval_dynamic.json", "dynamic DQL combined (as specified)")
    show(OUT / "eval_static.json", "static DQL combined (as specified)")
    show(OUT / "eval_lookahead_dynamic.json", "dynamic DQL lookahead variant")
    show(OUT / "eval_lookahead_static.json", "static DQL lookahead variant")
    show_baseline(OUT / "eval_baseline.json")
