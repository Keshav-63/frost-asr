"""Restore a compact LibriSpeech parquet cache (first 30 rows of clean/test and other/test)
from the HuggingFace datasets-server rows API so the existing wave-12 harness scripts
(experiments.full_libri_bench._iter_parquet / _decode_audio) can run unchanged.

The original Temp/opencode/librispeech parquet files were removed by temp cleanup; this
script rebuilds a parquet with the same column layout (audio struct{bytes,path}, text, id,
file, speaker_id, chapter_id) containing only the first N utterances per split.  Row order
and audio bytes are taken from openslr/librispeech_asr (same files as the original cache;
idx 0 = 6930-75918-0000 for test-clean).
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

TMP = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
OUT = TMP / "librispeech"
OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
DATASET = "openslr/librispeech_asr"


def fetch_json(url: str, tries: int = 4):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "frost-wave13-cache/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 + 2 * k)
    raise RuntimeError(f"failed {url}: {last}")


def fetch_bytes(url: str, tries: int = 4) -> bytes:
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "frost-wave13-cache/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 + 2 * k)
    raise RuntimeError(f"failed {url}: {last}")


def build_split(cfg: str, fname: str, n: int) -> list[dict]:
    rows = fetch_json(
        f"https://datasets-server.huggingface.co/rows?dataset={DATASET.replace('/', '%2F')}"
        f"&config={cfg}&split=test&offset=0&length={n}")
    got = rows["rows"]
    assert len(got) == n, (len(got), n)
    audios, texts, ids, files, spk, chap, durs = [], [], [], [], [], [], []
    for k, r in enumerate(got):
        row = r["row"]
        assert int(r["row_idx"]) == k
        au = row["audio"]
        if isinstance(au, list):
            au = au[0]
        raw = fetch_bytes(au["src"])
        x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        assert int(sr) == 16000, (cfg, k, sr)
        durs.append(len(x) / 16000.0)
        audios.append({"bytes": raw, "path": row.get("file", f"{row['id']}.flac")})
        texts.append(row["text"])
        ids.append(row["id"])
        files.append(row.get("file", ""))
        spk.append(row.get("speaker_id"))
        chap.append(row.get("chapter_id"))
        if (k + 1) % 10 == 0 or k == 0:
            print(f"  {cfg} row {k}: {row['id']} dur={len(x)/16000.0:.3f}s bytes={len(raw)}", flush=True)
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    tbl = pa.table({
        "file": pa.array(files, type=pa.string()),
        "audio": pa.array(audios, type=audio_type),
        "text": pa.array(texts, type=pa.string()),
        "speaker_id": pa.array(spk, type=pa.int64()),
        "chapter_id": pa.array(chap, type=pa.int64()),
        "id": pa.array(ids, type=pa.string()),
    })
    dest = OUT / fname
    pq.write_table(tbl, dest, compression="NONE")
    meta = {"split": cfg, "n": n, "ids": ids, "dur_s": durs,
            "refs": texts, "source": f"datasets-server:{DATASET}:{cfg}:test:0:{n}",
            "parquet_bytes": dest.stat().st_size}
    (OUT / f"cache_meta_{cfg}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {dest} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
    return meta


def main() -> int:
    # verify first rows of both configs quickly before downloading 30 each
    for cfg, expect in (("clean", "6930-75918-0000"), ("other", "7902-96591-0000")):
        j = fetch_json(f"https://datasets-server.huggingface.co/first-rows?dataset={DATASET.replace('/', '%2F')}&config={cfg}&split=test")
        rid = j["rows"][0]["row"]["id"]
        print(cfg, "row0", rid, "expected", expect)
        assert rid == expect, (cfg, rid, expect)
    build_split("clean", "test.clean.parquet", N)
    build_split("other", "test.other.parquet", N)

    # verify against stored wave12 baseline durations for the same first N rows
    for split, fname in (("test-clean", "test.clean.parquet"), ("test-other", "test.other.parquet")):
        meta = json.loads((OUT / f"cache_meta_{split.split('-')[1]}.json").read_text(encoding="utf-8"))
        recs = TMP / "wave12" / f"norm_{'clean' if split.endswith('clean') else 'other'}90.json.records.jsonl"
        base = {}
        for line in recs.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["variant"] == "baseline" and r["cond"] == "clean":
                base[int(r["idx"])] = r
        ok = 0
        for k in range(N):
            b = base.get(k)
            if b is None:
                continue
            d_ok = abs(float(b["base_dur_s"]) - meta["dur_s"][k]) < 1e-3
            r_ok = b["ref"].strip() == meta["refs"][k].strip()
            u_ok = b["uid"] == meta["ids"][k]
            if d_ok and r_ok and u_ok:
                ok += 1
            else:
                print("  MISMATCH", split, k, b["uid"], meta["ids"][k], b["base_dur_s"], meta["dur_s"][k], d_ok, r_ok, u_ok)
        print(f"verify {split}: {ok}/{N} baseline records match (uid+ref+duration)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
