#!/usr/bin/env python3
"""Attribution ladder (FROST_V2_SPEC §7.1) — P0 stage.

Runs, per manifest clip:
  A0  current v1 EN VAD session (streaming pushes, committed FINAL)
  A1  whole-file offline sherpa greedy (same parismita-en model)
  A2  own logit-path greedy    — pending P1 (null, status recorded)
  A3  logit path + beam/LM/hotwords (B0b) — pending P2 (null, status recorded)

Writes one JSON with texts, WER (when a reference exists), and per-entity
presence of correct/wrong forms per rung. Run on VM:
  PYTHONPATH=$HOME/frost-asr ~/stt-research/venv/bin/python \
    experiments/attribution_ladder.py --manifest data/jargon/manifest.json \
    --out results/attribution_ladder.json
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

HOME = Path.home()
STT = HOME / "stt-research"


def read_wav16(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)[:, 0]
    if sr != 16000:
        idx = np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def entity_presence(text: str, entities: list[dict]) -> dict:
    low = text.lower()
    out = {}
    for e in entities:
        correct_present = e["correct"].lower() in low
        wrong_present = [wf for wf in e.get("wrong_forms", []) if wf.lower() in low]
        out[e["correct"]] = {"correct_present": correct_present, "wrong_forms_present": wrong_present}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all clips")
    args = ap.parse_args()

    import sherpa_onnx

    from frost import FrostASR
    from frost.wer import wer

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    clips = manifest["clips"][: args.limit] if args.limit else manifest["clips"]

    rec = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(STT / "models/parismita-en/model.int8.onnx"),
        tokens=str(STT / "models/parismita-en/tokens.txt"),
        num_threads=1, decoding_method="greedy_search", provider="cpu")
    engine = FrostASR.from_en_vad(
        str(STT / "models/parismita-en/model.int8.onnx"),
        str(STT / "models/parismita-en/tokens.txt"),
        str(STT / "models/silero_vad_v5.onnx"),
        threads=1, min_silence_s=0.5, pad_s=0.4, max_seg_s=15.0)

    rows = []
    for clip in clips:
        wav_path = clip.get("wav_vm") or clip.get("wav")
        x = read_wav16(wav_path)
        # A1 whole-file offline greedy
        t0 = time.perf_counter()
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        a1_text = s.result.text.strip()
        a1_s = time.perf_counter() - t0
        # A0 v1 session (320 ms pushes)
        session = engine.create_session()
        t0 = time.perf_counter()
        chunk_n = int(16000 * 0.32)
        for i in range(0, len(x), chunk_n):
            session.push_audio(x[i:i + chunk_n], 16000)
        final = session.finalize()
        a0_text = final.committed_text
        a0_s = time.perf_counter() - t0
        ref = clip.get("ref")
        row = {
            "id": clip["id"], "split": clip.get("split"), "duration_s": round(len(x) / 16000.0, 2),
            "ref": ref,
            "A0_session": a0_text, "A1_offline_greedy": a1_text,
            "A2_logit_greedy": None, "A3_decoder_stack": None,
            "A2_status": "not_built_P1", "A3_status": "not_built_P2",
            "wer_A0": round(wer(ref, a0_text), 4) if ref else None,
            "wer_A1": round(wer(ref, a1_text), 4) if ref else None,
            "a1_decode_s": round(a1_s, 2), "a0_session_s": round(a0_s, 2),
            "entities_A0": entity_presence(a0_text, clip.get("entities", [])),
            "entities_A1": entity_presence(a1_text, clip.get("entities", [])),
        }
        rows.append(row)
        print(f"[ladder] {clip['id']} A0_wer={row['wer_A0']} A1_wer={row['wer_A1']} "
              f"A1={a1_text[:60]!r}", flush=True)

    payload = {"evidence_status": "MEASURED-LOCAL (VM, solo timing unless load noted)",
               "manifest": str(args.manifest), "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ladder] wrote {out} ({len(rows)} clips)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
