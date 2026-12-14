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
    _model = os.environ.get("FROST_EN_MODEL", str(_p110 / "model.int8.onnx"))
    _tokens = os.environ.get("FROST_EN_TOKENS", str(_p110 / "tokens.txt"))
    _vad = str(STT / "models/silero_vad_v5.onnx")
    if os.environ.get("FROST_EN_DECODER", "text") == "logit":
        # Logit drop-in: beam + CTC-WS per segment (B0b frozen config).
        engine = FrostASR.from_en_vad_logit(
            _model, os.environ.get("FROST_FRONTEND", str(STT / "models/frontend_hi.pt")),
            _tokens, _vad, threads=1, min_silence_s=0.5, pad_s=1.0, max_seg_s=15.0,
            ws_boost=5.0)
        _mode = "en_vad_logit"
    else:
        # Mode switch (web UI / benches): FROST_INTRA=off |
        # FROST_INTRA_MIN_SEG_S=6 FROST_INTRA_AGREE=3 FROST_INTRA_GUARD_S=1.28
        engine = FrostASR.from_en_vad(
            _model, _tokens, _vad,
            threads=1, min_silence_s=0.5, pad_s=1.0, max_seg_s=15.0,
            intra_commit=os.environ.get("FROST_INTRA", "on") != "off",
            intra_min_seg_s=float(os.environ.get("FROST_INTRA_MIN_SEG_S", "6.0")),
            intra_agree=int(os.environ.get("FROST_INTRA_AGREE", "2")),
            intra_guard_s=float(os.environ.get("FROST_INTRA_GUARD_S", "1.28")))
        _mode = "en_vad_segment"
    session = engine.create_session()
    print(f"READY mode={_mode}(en-offline)", file=sys.stderr, flush=True)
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
        try:
            evs = session.push_audio(arr, 16000)
        except BrokenPipeError:
            raise
        except Exception:  # noqa: BLE001 - one bad chunk must not kill session
            import traceback

            traceback.print_exc()
            out.write("ERROR\tpush_audio_failed\n")
            out.flush()
            continue
        for ev in evs:
            tag = "COMMIT" if ev.stability == "committed" else "PROV"
            txt = ev.text.replace("\n", " ").replace("\t", " ")
            out.write(f"{tag}\t{txt}\n")
            out.flush()
    try:
        final_text = session.finalize().committed_text
    except BrokenPipeError:
        raise
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        out.write("ERROR\tfinalize_failed\n")
        out.flush()
        final_text = getattr(session, "committed_text", "") or ""
    out.write(f"FINAL\t{final_text.replace(chr(10), ' ')}\n")
    out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
