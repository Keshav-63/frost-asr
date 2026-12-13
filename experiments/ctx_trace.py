#!/usr/bin/env python3
"""Ctxwin trace capture for confidence/agreement diagnostic (offline analysis).

Same loop as indic_context_commit.run_utt (W12 S2 L2 R2 window-norm default),
but records per-window traces: committed id zone, per-frame max-prob and
entropy (over the 257 Hindi CTC classes) for every window frame, and the
final collapsed pieces with their committed-frame spans. Analysis is done
offline (scripts/analyze_trace.py): does stability (cross-window agreement),
max-prob, or entropy predict which committed tokens are wrong?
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


def run_utt_traced(sess, raw, W, S, L_enc, R_enc, tokens):
    torch.set_num_threads(1)
    T = raw.shape[1]
    committed_ids: list[int] = []
    committed_frame_of_window: list[int] = []  # window index that committed each frame
    windows = []
    next_frame = 0
    compute_s = 0.0
    total_enc_frames = T // 4
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    start = 0
    wi = 0
    while start < T:
        end = min(T, start + W)
        seg = raw[:, start:end]
        seg = (seg - seg.mean(dim=1, keepdim=True)) / seg.std(dim=1, keepdim=True).clamp(min=1e-5)
        t0 = time.perf_counter()
        outs = sess.run(None, {iname: seg.numpy()[None].astype(np.float32),
                               lname: np.array([end - start], dtype=np.int64)})
        compute_s += time.perf_counter() - t0
        logprobs = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        hindi = logprobs[:, HINDI]
        probs = np.exp(hindi - hindi.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        maxprob = probs.max(axis=-1)
        entropy = -(probs * np.log(probs + 1e-12)).sum(axis=-1)
        ids = hindi.argmax(-1)
        start_enc = start // 4
        lo = max(next_frame, start_enc + L_enc) if start > 0 else next_frame
        hi = start_enc + len(ids) - R_enc
        final_win = end >= T
        if final_win:
            hi = start_enc + len(ids)
        committed_here = []
        if hi > lo:
            for g in range(lo, min(hi, total_enc_frames)):
                committed_ids.append(int(ids[g - start_enc]))
                committed_here.append(g)
                committed_frame_of_window.append(wi)
            next_frame = min(max(hi, lo), total_enc_frames)
        windows.append({
            "wi": wi, "start_s": start * 0.01, "end_s": end * 0.01,
            "start_enc": start_enc, "n_enc": int(len(ids)),
            "ids": [int(x) for x in ids],
            "maxprob": [round(float(x), 4) for x in maxprob],
            "entropy": [round(float(x), 4) for x in entropy],
            "committed_lo": lo, "committed_hi": min(hi, total_enc_frames),
        })
        wi += 1
        if final_win:
            break
        start += S
    # collapse with spans: pieces -> (token_id offset, frame_start, frame_end_exclusive)
    pieces, spans = [], []
    prev, span_start = None, 0
    for gi, i in enumerate(committed_ids):
        if i != prev and i != 256:
            if prev is not None and prev != 256:
                spans.append((span_start, gi))
            pieces.append(tokens[1536 + i])
            span_start = gi
        prev = i
    if committed_ids and prev != 256:
        spans.append((span_start, len(committed_ids)))
    text = "".join(pieces).replace("▁", " ").strip()
    return {"hyp": text, "compute_s": round(compute_s, 3), "windows": windows,
            "pieces": pieces, "spans": spans, "committed_ids": committed_ids,
            "committed_from_window": committed_frame_of_window}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(HOME / "stt-research/data/bench/mucs"))
    ap.add_argument("--refs", default=str(HOME / "stt-research/data/bench/mucs_refs.json"))
    ap.add_argument("--tokens", default=str(HOME / "stt-research/models/parismita/tokens.txt"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--wav-file", default="", help="single wav override (long-form; refs dict form)")
    ap.add_argument("--window-s", type=float, default=12.0)
    ap.add_argument("--step-s", type=float, default=2.0)
    ap.add_argument("--left-s", type=float, default=2.0)
    ap.add_argument("--right-s", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from frost.nemo_conformer import mel_frontend
    from frost.wer import corpus_wer

    fb, window = load_frontend()
    tokens = [ln.split()[0] for ln in Path(args.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    if isinstance(refs_raw, dict):
        refs = {Path(args.wav_file).stem if args.wav_file else "long": refs_raw.get("text", "")}
    else:
        refs = {r["id"]: r["text"] for r in refs_raw}
    wavs = [Path(args.wav_file)] if args.wav_file else sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    import onnxruntime as ort
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    W = int(args.window_s * 100); S = int(args.step_s * 100)
    L_enc = int(args.left_s / 0.04); R_enc = int(args.right_s / 0.04)

    rows, refs_l, hyps_l = [], [], []
    for wav in wavs:
        wave = torch.from_numpy(sf.read(str(wav), dtype="float32")[0])
        with torch.no_grad():
            raw = mel_frontend(wave, fb, window, normalize="none")
        r = run_utt_traced(sess, raw, W, S, L_enc, R_enc, tokens)
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(r["hyp"])
        rows.append({"id": wav.stem, "ref": refs.get(wav.stem, ""), **r})
        print(f"[trace] {wav.stem} windows={len(r['windows'])} hyp={r['hyp'][:40]!r}", flush=True)
        del wave, raw
        gc.collect()

    summary = {"wer": round(corpus_wer(refs_l, hyps_l), 4) if rows else None, "n": len(rows),
               "config": {"W": args.window_s, "S": args.step_s, "L": args.left_s, "R": args.right_s}}
    print(f"[trace] SUMMARY {summary}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    print(f"[trace] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
