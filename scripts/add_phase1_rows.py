#!/usr/bin/env python3
"""Append Phase-1 MEASURED-LOCAL rows to results/historical_baselines.csv.

Idempotent: a row is skipped if its source json filename already appears
in the CSV's notes column. Reads the three indic_arms result files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "historical_baselines.csv"
HW = "keshav-dev-vm AMD EPYC 7763 1c/2t AVX2 842MiB"
NORM = "frost.wer.normalize (NFKC+lower, punct->space, marks kept)"


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def main() -> None:
    existing = CSV_PATH.read_text(encoding="utf-8") if CSV_PATH.exists() else ""
    fields = ["model", "task_language", "dataset", "split", "utterance_count",
              "reference_normaliser", "decode_mode", "wer", "cer", "rtf",
              "threads", "hardware", "latency_statistic", "source_file",
              "evidence_status", "notes"]
    new: list[list] = []

    def add(src: str, arm: str, row: list) -> None:
        if src not in existing:
            new.append(row)

    d = load("indic_arms_mucs20_t1.json")
    for arm, mode_notes in [
        ("offline", "offline whole-utterance"),
        ("naive", "naive independent 2s chunks concatenated"),
        ("sliding", "sliding window 6s step2 LocalAgreement-lite"),
    ]:
        s = d["summary"][arm]
        add("indic_arms_mucs20_t1.json", arm,
            ["indicconformer-hi sherpa int8", "hi mixed (MUCS)", "MUCS bench first20 sorted (single talker 598753)", "bench", "20",
             NORM, mode_notes + ", sherpa OfflineRecognizer.from_nemo_ctc greedy", s["wer"], s["cer"], s["rtf"], "1",
             HW, "", "results/indic_arms_mucs20_t1.json", "MEASURED-LOCAL",
             "Phase1 MUCSx20 118s audio; peakRSS in json. Naive collapse vs offline is the context-sensitivity signal."])

    d4 = load("indic_naive4_mucs20_t1.json")
    s = d4["summary"]["naive"]
    add("indic_naive4_mucs20_t1.json", "naive",
        ["indicconformer-hi sherpa int8", "hi mixed (MUCS)", "MUCS bench first20 sorted", "bench", "20",
         NORM, "naive independent 4s chunks concatenated", s["wer"], s["cer"], s["rtf"], "1",
         HW, "", "results/indic_naive4_mucs20_t1.json", "MEASURED-LOCAL", "Phase1 chunk-size sensitivity."])

    d10 = load("indic_sliding10_mucs20_t1.json")
    s = d10["summary"]["sliding"]
    add("indic_sliding10_mucs20_t1.json", "sliding",
        ["indicconformer-hi sherpa int8", "hi mixed (MUCS)", "MUCS bench first20 sorted", "bench", "20",
         NORM, "sliding window 10s step2 (degenerates to offline: all utts <=10s)", s["wer"], s["cer"], s["rtf"], "1",
         HW, "", "results/indic_sliding10_mucs20_t1.json", "MEASURED-LOCAL",
         "Null config on short utts; long-form needed for meaningful sliding cost."])

    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in new:
            w.writerow(r)
    print(f"appended {len(new)} rows")


if __name__ == "__main__":
    main()
