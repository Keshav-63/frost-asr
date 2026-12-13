#!/usr/bin/env python3
"""Seed results/historical_baselines.csv from prior-session measured reports.

Every row is PUBLISHED-REPORTED-PRIOR-LOCAL in the sense of the blueprint:
measured in the earlier VM session (REPORT_V18 / RUNBOOK), NOT re-measured
by FROST yet. Rows that are re-run in Phase 1 get new MEASURED-LOCAL rows;
this file is append/seed only, never silently edited.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "historical_baselines.csv"

FIELDS = ["model", "task_language", "dataset", "split", "utterance_count",
          "reference_normaliser", "decode_mode", "wer", "cer", "rtf",
          "threads", "hardware", "latency_statistic", "source_file",
          "evidence_status", "notes"]

ROWS = [
    ["zipformer-transducer-indian-en (candidate B, sherpa int8)", "en-IN", "Monsoon", "bench", "100",
     "project-normaliser (see smoke_sherpa_offline.normalize)", "sherpa OnlineRecognizer greedy, 100ms chunks", "0.2245", "", "0.034", "1",
     "keshav-dev-vm 1c AVX2 842MiB", "median first token 1.5s audio fed", "Desktop/stt-inference/docs/REPORT_V18_STREAMING_CANDIDATES_TEST.md:15-19",
     "PRIOR-MEASURED", "True streaming encode-once. Accuracy far behind Whisper-base same subset."],
    ["whisper-base CT2 (en-base route)", "en-IN", "Monsoon", "bench", "100",
     "project-normaliser", "beam5 (final)", "0.0915", "", "", "",
     "keshav-dev-vm", "", "Desktop/stt-inference/docs/REPORT_V18_STREAMING_CANDIDATES_TEST.md:19",
     "PRIOR-MEASURED", "Offline/batch comparison on identical subset; beam1 WER 0.110 same source."],
    ["zipformer2-char-ctc (candidate A, sherpa int8 true-streaming)", "hi/hinglish mixed-script", "MUCS", "bench", "20",
     "project-normaliser", "sherpa OnlineRecognizer, 100ms chunks", "0.464", "", "0.058", "1",
     "keshav-dev-vm 1c AVX2 842MiB", "median first token 0.65s fed", "Desktop/stt-inference/docs/REPORT_V18_STREAMING_CANDIDATES_TEST.md:21-25",
     "PRIOR-MEASURED", "Same weights full-context fp32 torch: WER 0.425 (next row)."],
    ["zipformer2-char-ctc (candidate A, torch full-context fp32)", "hi/hinglish", "MUCS", "bench", "20",
     "project-normaliser", "author eval full-context", "0.425", "", "", "",
     "VM (torch)", "", "Desktop/stt-inference/docs/REPORT_V18_STREAMING_CANDIDATES_TEST.md:22",
     "PRIOR-MEASURED", "Streaming+int8 cost vs fp32 full-context ~+4-5 abs WER."],
    ["zipformer2-char-ctc (candidate A, sherpa int8 true-streaming)", "hi/hinglish", "CS-FLEURS", "bench", "20",
     "project-normaliser", "sherpa OnlineRecognizer", "0.370", "", "0.058", "1",
     "keshav-dev-vm", "median first token 0.8s fed", "Desktop/stt-inference/docs/REPORT_V18_STREAMING_CANDIDATES_TEST.md:23-25",
     "PRIOR-MEASURED", "Torch full-context fp32 same subset: 0.320."],
    ["indicconformer-hi sherpa int8 offline (parismita export)", "hi Devanagari", "FLEURS-hi", "test?", "126",
     "project-normaliser", "sherpa OfflineRecognizer.from_nemo_ctc greedy", "0.065", "", "0.23 route-level", "",
     "keshav-dev-vm", "", "Desktop/stt-inference/RUNBOOK.md:52",
     "PRIOR-MEASURED-UNVERIFIED-SPLIT", "RUNBOOK says x126; exact split/normaliser to re-verify in Phase 1. Historical normaliser stripped Devanagari combining marks (see frost/wer.py). Do NOT compare across scripts."],
    ["nemotron-3.5-asr-streaming-0.6b sherpa int8", "multilingual", "chunk-feed bench", "", "",
     "-", "160ms chunks", "", "", "26-32", "1",
     "keshav-dev-vm 1c 842MiB", "~5s compute per 160ms chunk", "Desktop/stt-inference/docs/REPORT_V18_STREAMING_CANDIDATES_TEST.md:60-62",
     "PRIOR-MEASURED", "True streaming but infeasible on this VM. Hardware-specific, not a model claim."],
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(ROWS)
    print(f"wrote {OUT} ({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
