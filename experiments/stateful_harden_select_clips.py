"""Scan LibriSpeech parquet files for clip durations (audio header only), select out-of-set long
probe clips + short/FPR clips, excluding the 180-clip (stride 21/48) and 60+30 (stride 43/97)
subsets. Saves harden_sets.json. CPU-light, no ORT."""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

TMP = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\Keshav suthar\AppData\Local")) / "Temp" / "opencode"
HD = TMP / "stateful_harden"
LIB = TMP / "librispeech"


def subset_sets(total, n):
    stride = max(1, total // n)
    out = set()
    i = 0
    while len(out) < n and i < total:
        out.add(i); i += stride
    return out, stride


def main():
    out = {"sets": {}}
    cache = {}
    for sname, fname in (("test-clean", "test.clean.parquet"), ("test-other", "test.other.parquet")):
        t0 = time.time()
        pf = pq.ParquetFile(LIB / fname)
        total = pf.metadata.num_rows
        idx180, st180 = subset_sets(total, 120 if sname == "test-clean" else 60)
        idx90, st90 = subset_sets(total, 60 if sname == "test-clean" else 30)
        meta = []
        g = 0
        for batch in pf.iter_batches(batch_size=64, columns=["audio", "text", "id", "file"]):
            audios = batch.column("audio").to_pylist()
            texts = batch.column("text").to_pylist()
            ids = batch.column("id").to_pylist()
            files = batch.column("file").to_pylist()
            for j in range(len(texts)):
                raw = audios[j]
                b = raw["bytes"] if isinstance(raw, dict) else raw
                info = sf.info(io.BytesIO(b))
                meta.append({"idx": g + j, "dur": info.frames / info.samplerate, "text": texts[j], "id": ids[j], "file": files[j]})
            g += len(texts)
        long_out = [m for m in meta if m["dur"] >= 9.0 and m["idx"] not in idx180 and m["idx"] not in idx90]
        short_out = [m for m in meta if 1.5 <= m["dur"] <= 4.5 and m["idx"] not in idx180 and m["idx"] not in idx90]
        long_out.sort(key=lambda m: m["idx"])
        short_out.sort(key=lambda m: m["idx"])
        # spread selection across row order
        def spread(lst, n):
            if len(lst) <= n:
                return lst
            step = (len(lst) - 1) / (n - 1)
            return [lst[int(round(i * step))] for i in range(n)]
        # clean: 20 long + 8 short ; other: 20 long + 8 short
        n_long = 20; n_short = 8
        sel_long = spread(long_out, n_long)
        sel_short = spread(short_out, n_short)
        out["sets"][sname] = {
            "total_rows": total, "stride180": st180, "stride90": st90,
            "n_out_of_set_ge9s": len(long_out), "n_out_of_set_short": len(short_out),
            "long": [{"idx": m["idx"], "dur_s": round(m["dur"], 3), "id": m["id"], "file": m["file"], "text": m["text"]} for m in sel_long],
            "short": [{"idx": m["idx"], "dur_s": round(m["dur"], 3), "id": m["id"], "file": m["file"], "text": m["text"]} for m in sel_short],
        }
        print(sname, "rows", total, "out-of-set >=9s:", len(long_out), "short:", len(short_out),
              "selected long durs:", [round(m["dur"], 1) for m in sel_long], "time", round(time.time() - t0, 1))
    # check whether clean row 1455 is in long_out and its duration
    (HD / "harden_sets.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", HD / "harden_sets.json")


if __name__ == "__main__":
    main()
