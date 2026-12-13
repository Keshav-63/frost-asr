#!/usr/bin/env python3
"""Live FrostASR windowed session server (stdin PCM -> stdout events).

Reads raw int16 mono 16 kHz PCM chunks (320 ms) from stdin, pushes them into
a FrostASR blackbox-window session over the OFFLINE English NeMo FastConformer
CTC model (parismita en int8) -- i.e. our Frost streaming conversion
(buffered prefix re-decode + evidence gate), NOT a native streaming model.
Prints COMMIT\\t<text> / PROV\\t<text> lines (flushed) as they occur, and a
FINAL\\t<committed> line at EOF. The local mic client pipes VM stdout back
to the user's terminal.

Run on VM:
  PYTHONPATH=~/frost-asr ~/stt-research/venv/bin/python experiments/live_windowed_server.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from frost import FrostASR

HOME = Path.home()
STT = HOME / "stt-research"
CHUNK_SAMPLES = 5120  # 320 ms @ 16 kHz


def main() -> int:
    engine = FrostASR.from_sherpa_indic(
        str(STT / "models/parismita-en/model.int8.onnx"),
        str(STT / "models/parismita-en/tokens.txt"),
        threads=1, step_s=2.0, hold_words=2, min_prefix_s=3.0, max_step_s=20.0)
    session = engine.create_session()
    print("READY mode=blackbox_window(en-offline)", file=sys.stderr, flush=True)
    out = sys.stdout
    buf = sys.stdin.buffer
    while True:
        data = buf.read(CHUNK_SAMPLES * 2)
        if not data:
            break
        if len(data) % 2:
            data = data[:-1]
        arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if len(arr) == 0 or not np.any(arr):
            continue  # client silence gate: never decode digital silence
        for ev in session.push_audio(arr, 16000):
            tag = "COMMIT" if ev.stability == "committed" else "PROV"
            out.write(f"{tag}\t{ev.text}\n")
            out.flush()
    final = session.finalize()
    # finalize may emit commit events not returned via push; committed_text is authoritative
    out.write(f"FINAL\t{final.committed_text}\n")
    out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
