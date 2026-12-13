#!/usr/bin/env python3
"""Live v2 streaming server (stdin PCM -> stdout COMMIT/PROV/FINAL).

Session: StreamSessionV2 over parismita-en (grid windows + logit fusion +
beam decode + frontier commits + ghost/provisional channels). WS boost=5
(dev-frozen from B0b). All audio fed incl. silence.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from frost import FrostASR

HOME = Path.home()
STT = HOME / "stt-research"
CHUNK_SAMPLES = 5120


def main() -> int:
    engine = FrostASR.from_en_stream_v2(
        str(STT / "models/parismita-en/model.int8.onnx"),
        str(STT / "models/frontend_hi.pt"),
        str(STT / "models/parismita-en/tokens.txt"),
        threads=1, ws_boost=5.0)
    session = engine.create_session()
    print("READY mode=stream_v2(en-offline)", file=sys.stderr, flush=True)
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
