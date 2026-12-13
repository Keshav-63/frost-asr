#!/usr/bin/env python3
"""Live English VAD-segment FrostASR server (stdin PCM -> stdout COMMITs).

Reads raw int16 mono 16 kHz PCM chunks (320 ms) from stdin and pushes them
into an EnglishVadSegmentSession over the OFFLINE parismita-en model: Silero
VAD (server-side) segments the stream, each completed segment is decoded
once by the sherpa offline recognizer and committed immutably at segment
end. Decode cost is O(segment), independent of session length -- unlike the
growing-prefix windowed route whose lag snowballs (swarm session audit P0).

Prints COMMIT\\t<text> lines as segments commit and FINAL\\t<committed> at EOF.
All audio (including silence) is fed through: splicing silence out warps
timing and starves the VAD (swarm mic audit #3).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from frost import FrostASR

HOME = Path.home()
STT = HOME / "stt-research"
CHUNK_SAMPLES = 5120  # 320 ms @ 16 kHz


def main() -> int:
    # Default EN model: Parakeet TDT-CTC 110M (Monsoon 8.5% offline / 7.93% session,
    # rescues LED/UIs/DDR/Pentonic acoustically). Override with FROST_EN_MODEL/FROST_EN_TOKENS
    # (e.g. parismita-en) to revert.
    _p110 = STT / "models/parakeet110/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8"
    engine = FrostASR.from_en_vad(
        os.environ.get("FROST_EN_MODEL", str(_p110 / "model.int8.onnx")),
        os.environ.get("FROST_EN_TOKENS", str(_p110 / "tokens.txt")),
        str(STT / "models/silero_vad_v5.onnx"),
        threads=1, min_silence_s=0.5, pad_s=0.4, max_seg_s=15.0)
    session = engine.create_session()
    print("READY mode=en_vad_segment(en-offline)", file=sys.stderr, flush=True)
    out = sys.stdout
    buf = sys.stdin.buffer
    while True:
        data = buf.read(CHUNK_SAMPLES * 2)
        if not data:
            break
        if len(data) % 2:
            data = data[:-1]
        arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if len(arr) == 0:
            continue
        for ev in session.push_audio(arr, 16000):
            tag = "COMMIT" if ev.stability == "committed" else "PROV"
            out.write(f"{tag}\t{ev.text}\n")
            out.flush()
    final = session.finalize()
    out.write(f"FINAL\t{final.committed_text}\n")
    out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
