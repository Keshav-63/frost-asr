#!/usr/bin/env python3
"""Local live Frost server: Parakeet-TDT-0.6B-v2 int8 inside the Frost
English VAD session (gated intra-commits), running on THIS laptop.

Same wire protocol as live_envad_server.py (VM): stdin PCM16 16 kHz mono
chunks -> stdout COMMIT/PROV/FINAL lines. The VM is parked; the whole
engine (Frost code + sherpa-onnx + model + Silero VAD) runs locally.

Env knobs:
  FROST_INTRA=off|on, FROST_INTRA_MIN_SEG_S, FROST_INTRA_AGREE,
  FROST_INTRA_GUARD_S   (same semantics as the VM server)
  FROST_THREADS         recognizer threads (default 4 = all laptop cores)
  FROST_06B_DIR         model dir (default models-native/parakeet06b-v2)
  FROST_VAD             silero vad onnx path
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from frost import FrostASR

ROOT = Path(__file__).resolve().parents[1]
CHUNK_SAMPLES = 5120  # 320 ms @ 16 kHz


def main() -> int:
    mdir = Path(os.environ.get("FROST_06B_DIR", str(ROOT / "models-native/parakeet06b-v2")))
    vad = os.environ.get("FROST_VAD", str(ROOT / "models-native/silero_vad_v5.onnx"))
    threads = int(os.environ.get("FROST_THREADS", "2"))  # 2 physical cores: t=2 measured best
    # Opt-in dual-model display: FROST_PROV110_DIR=<110M sherpa dir> routes
    # legacy provisional decodes to the small CTC model (2.7-3.5x faster,
    # ~16% word churn at commit; commits always 0.6B). Default off.
    prov_rec = None
    prov_dir = os.environ.get("FROST_PROV110_DIR", "")
    if prov_dir:
        import sherpa_onnx

        prov_rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(Path(prov_dir) / "model.int8.onnx"),
            tokens=str(Path(prov_dir) / "tokens.txt"),
            num_threads=1, decoding_method="greedy_search", provider="cpu")
    engine = FrostASR.from_en_vad_transducer(
        str(mdir / "encoder.int8.onnx"), str(mdir / "decoder.int8.onnx"),
        str(mdir / "joiner.int8.onnx"), str(mdir / "tokens.txt"), vad,
        threads=threads, min_silence_s=0.5,
        pad_s=float(os.environ.get("FROST_PAD_S", "0.4")),
        max_seg_s=float(os.environ.get("FROST_MAX_SEG_S", "20.0")),
        intra_commit=os.environ.get("FROST_INTRA", "on") != "off",
        intra_min_seg_s=float(os.environ.get("FROST_INTRA_MIN_SEG_S", "6.0")),
        intra_agree=int(os.environ.get("FROST_INTRA_AGREE", "2")),
        intra_guard_s=float(os.environ.get("FROST_INTRA_GUARD_S", "1.28")),
        feature_dim=128, model_type="nemo_transducer",
        # Opt-in beam+hotwords (measured: entities 6/6, ~1.5x decode cost):
        # FROST_DECODING_METHOD=modified_beam_search FROST_HOTWORDS=<file>
        decoding_method=os.environ.get("FROST_DECODING_METHOD", "greedy_search"),
        hotwords_file=os.environ.get("FROST_HOTWORDS", ""),
        hotwords_score=float(os.environ.get("FROST_HOTWORDS_SCORE", "1.5")),
        prov_recognizer=prov_rec,
        stale_display=os.environ.get("FROST_STALE_DISPLAY", "") == "1")
    session = engine.create_session()
    print("READY mode=en_vad_segment(parakeet06b-local)", file=sys.stderr, flush=True)
    out = sys.stdout

    def emit(arr) -> None:
        # One bad chunk must not kill the session: log ERROR, keep going;
        # FINAL backstop carries committed text (fault-injection verified).
        try:
            evs = session.push_audio(arr, 16000)
        except BrokenPipeError:
            raise
        except Exception:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            out.write("ERROR\tpush_audio_failed\n")
            out.flush()
            return
        for ev in evs:
            tag = "COMMIT" if ev.stability == "committed" else "PROV"
            txt = ev.text.replace("\n", " ").replace("\t", " ")
            out.write(f"{tag}\t{txt}\n")
            out.flush()

    # Unbuffered short reads: BufferedReader.read(n) on Windows pipes waits
    # until n bytes arrive (measured: 100ms pieces held up to 300ms).
    # os.read returns whatever is available; push in <=100ms quanta (the
    # session re-slices to 1600-sample VAD feeds internally anyway).
    pending = bytearray()
    QUANTA = 3200  # bytes = 1600 samples = 100 ms @16k
    while True:
        chunk = os.read(0, 65536)
        if not chunk:
            break
        pending += chunk
        while len(pending) >= QUANTA:
            arr = np.frombuffer(bytes(pending[:QUANTA]), dtype=np.int16).astype(np.float32) / 32768.0
            del pending[:QUANTA]
            emit(arr)
    if len(pending) >= 2:
        session._finalizing = True  # remainder push must not fire a prov decode pre-finalize
        if len(pending) % 2:
            pending = pending[:-1]
        emit(np.frombuffer(bytes(pending), np.int16).astype(np.float32) / 32768.0)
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
