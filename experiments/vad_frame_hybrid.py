#!/usr/bin/env python3
"""VAD-segment frame-commit hybrid (frame-level decode with segment context).

Diagnosis from vad_hybrid experiments:
  * long10_hi (121.7 s): VAD-segment decode 12.36% beats ctxwin W20S4 19.1%.
  * long_hi3 (36.8 s): ctxwin W20S4 6.33% beats VAD-segment 18.99% -- segment
    boundaries lose cross-boundary context; short segments decode junk.
Fix tested here: decode each VAD segment with +-context_s of neighboring
speech (frame-level ORT graph, per-window norm over the extended window),
but COMMIT only encoder frames whose audio time lies inside the segment
core. Silence gaps between segments contribute no frames. This is ctxwin
anchored at natural boundaries instead of a fixed grid.

Usage (VM):
  python experiments/vad_frame_hybrid.py --wav-file long10_hi.wav \
      --refs long10_hi_refs.json --context-s 4 --out results/vadframe_long10_c4.json
"""
import argparse
import gc
import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

HOME = Path.home()
NEMO = HOME / "stt-research/models/indic-nemo/indicconformer_stt_hi_hybrid_rnnt_large.nemo"
ONNX = HOME / "stt-research/models/parismita/hi/model.int8.onnx"
VAD_MODEL = HOME / "stt-research/models/silero_vad_v5.onnx"
HINDI = list(range(1536, 1792)) + [5632]


def load_frontend():
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "model_weights.ckpt"
        with tarfile.open(str(NEMO)) as tar:
            m = next(x for x in tar.getmembers() if x.name.endswith("model_weights.ckpt"))
            f = tar.extractfile(m)
            with ckpt.open("wb") as out:
                while True:
                    c = f.read(1 << 20)
                    if not c:
                        break
                    out.write(c)
        sd = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=True)
    fb = sd["preprocessor.featurizer.fb"].float().clone()
    win = sd["preprocessor.featurizer.window"].float().clone()
    del sd
    gc.collect()
    return fb, win


def vad_ranges(x, threshold=0.5, min_silence_s=0.5, min_speech_s=0.3):
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence_s
    cfg.silero_vad.min_speech_duration = min_speech_s
    cfg.sample_rate = 16000
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=300)
    for i in range(0, len(x), 1600):
        vad.accept_waveform(x[i:i + 1600])
    vad.flush()
    out = []
    while not vad.empty():
        s = vad.front  # property; .start in SAMPLES
        vad.pop()
        if len(s.samples) >= 1600:
            out.append((int(s.start), int(s.start) + len(s.samples)))
    return out


def collapse(ids, tokens):
    pieces, prev = [], None
    for i in ids:
        if i != prev and i != 256:
            pieces.append(tokens[1536 + i])
        prev = i
    return "".join(pieces).replace("▁", " ").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-file", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--context-s", type=float, default=4.0)
    ap.add_argument("--min-silence-s", type=float, default=0.5)
    ap.add_argument("--norm-mode", choices=["window", "segment"], default="window",
                    help="window: norm over extended window; segment: norm over core only (stats applied to extended)")
    args = ap.parse_args()

    from frost.nemo_conformer import mel_frontend
    from frost.wer import corpus_wer, corpus_cer

    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    ref = refs_raw.get("text", "") if isinstance(refs_raw, dict) else refs_raw[0]["text"]

    torch.set_num_threads(1)
    fb, window = load_frontend()
    tokens = [ln.split()[0] for ln in (HOME / "stt-research/models/parismita/tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    wave_np, sr = sf.read(str(args.wav_file), dtype="float32")
    if wave_np.ndim > 1:
        wave_np = wave_np[:, 0]
    assert sr == 16000, sr
    t0 = time.perf_counter()
    with torch.no_grad():
        raw = mel_frontend(torch.from_numpy(wave_np), fb, window, normalize="none")  # (80, Tmel)
    mel_s = time.perf_counter() - t0
    ranges = vad_ranges(wave_np, min_silence_s=args.min_silence_s)
    print(f"[vadframe] {len(ranges)} segments, mel_time={mel_s:.2f}s", flush=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    Tmel = raw.shape[1]
    ctx_mel = int(args.context_s * 100)
    committed: list[int] = []
    compute_s = 0.0
    seg_rows = []
    for si, (s_samp, e_samp) in enumerate(ranges):
        s_mel, e_mel = s_samp // 160, e_samp // 160
        ws = max(0, s_mel - ctx_mel)
        ws = (ws // 4) * 4  # align to encoder-frame grid (subsampling phase)
        we = min(Tmel, e_mel + ctx_mel)
        seg = raw[:, ws:we]
        if args.norm_mode == "window":
            norm = (seg - seg.mean(dim=1, keepdim=True)) / seg.std(dim=1, keepdim=True).clamp(min=1e-5)
        else:  # segment stats over core, applied to extended window
            core = raw[:, s_mel:e_mel]
            mu = core.mean(dim=1, keepdim=True)
            sd_ = core.std(dim=1, keepdim=True).clamp(min=1e-5)
            norm = (seg - mu) / sd_
        t1 = time.perf_counter()
        outs = sess.run(None, {iname: norm.numpy()[None].astype(np.float32),
                               lname: np.array([we - ws], dtype=np.int64)})
        compute_s += time.perf_counter() - t1
        logprobs = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        ids = logprobs[:, HINDI].argmax(-1)
        start_enc = ws // 4
        core_lo = (s_mel + 3) // 4  # first enc frame centered at/after segment start
        core_hi = (e_mel + 3) // 4
        lo = max(0, core_lo - start_enc)
        hi = min(len(ids), core_hi - start_enc)
        seg_ids = [int(x) for x in ids[lo:hi]] if hi > lo else []
        committed.extend(seg_ids)
        seg_rows.append({"seg": si, "start_s": round(s_samp / 16000, 2), "end_s": round(e_samp / 16000, 2),
                         "hyp": collapse(seg_ids, tokens)})
        print(f"[vadframe] seg{si} [{s_samp/16000:.1f},{e_samp/16000:.1f}] hyp={seg_rows[-1]['hyp'][:50]!r}", flush=True)

    text = collapse(committed, tokens)
    dur = len(wave_np) / 16000.0
    summary = {"wer": round(corpus_wer([ref], [text]), 4), "cer": round(corpus_cer([ref], [text]), 4),
               "rtf_compute": round(compute_s / dur, 4) if dur else None,
               "audio_s": round(dur, 1), "n_segments": len(ranges),
               "context_s": args.context_s, "norm_mode": args.norm_mode}
    print(f"[vadframe] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "hyp": text, "ref": ref, "rows": seg_rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[vadframe] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
