#!/usr/bin/env python3
"""Context-window commit conversion for IndicConformer (no training).

Slide a W-second mel window over the utterance (step S). Run the sherpa
graph per window. Commit encoder frame g's CTC id ONLY when the current
window gives it >= L seconds of left context and >= R seconds of right
context (frames are decoded multiple times; each frame is committed once,
from a window where its context guarantees hold). Collapsed committed ids
-> text. This trades bounded latency (R + step) and W/step x compute for
accuracy approaching the offline model, with NO training and NO stale state.

Normalization variants: window (per-window stats, streaming-realistic),
global (full-utterance stats, oracle bound), frozen2s (first-2s stats).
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


def window_mel(raw: torch.Tensor, s: int, e: int, mode: str, global_stats) -> torch.Tensor:
    seg = raw[:, s:e]
    if mode == "window":
        return (seg - seg.mean(dim=1, keepdim=True)) / seg.std(dim=1, keepdim=True).clamp(min=1e-5)
    if mode == "global":
        mu, sd_ = global_stats
        return (seg - mu) / sd_
    if mode == "frozen2s":
        mu, sd_ = global_stats
        return (seg - mu) / sd_
    raise ValueError(mode)


def run_utt(sess, raw, mode, W, S, L_enc, R_enc, tokens, frozen_stats):
    torch.set_num_threads(1)
    T = raw.shape[1]
    global_stats = None
    if mode == "global":
        global_stats = (raw.mean(dim=1, keepdim=True), raw.std(dim=1, keepdim=True).clamp(min=1e-5))
    committed_ids: list[int] = []  # 257-class ids in frame order
    commit_audio_t: list[float] = []  # audio time (s) when each frame committed
    next_frame = 0
    compute_s = 0.0
    n_windows = 0
    total_enc_frames = T // 4
    iname, lname = sess.get_inputs()[0].name, sess.get_inputs()[1].name
    start = 0
    while start < T:
        end = min(T, start + W)
        seg = window_mel(raw, start, end, mode, frozen_stats if mode == "frozen2s" else global_stats)
        t0 = time.perf_counter()
        outs = sess.run(None, {iname: seg.numpy()[None].astype(np.float32),
                               lname: np.array([end - start], dtype=np.int64)})
        compute_s += time.perf_counter() - t0
        n_windows += 1
        logprobs = max((o for o in outs if isinstance(o, np.ndarray) and o.dtype.kind == "f"), key=lambda o: o.size)[0]
        hindi = logprobs[:, HINDI]
        ids = hindi.argmax(-1)  # (Tenc_win,)
        start_enc = start // 4
        # commit zone: [max(next_frame, start_enc+L_enc) .. start_enc+len(ids)-R_enc)
        # left guard waived at stream start (no earlier audio exists)
        lo = max(next_frame, start_enc + L_enc) if start > 0 else next_frame
        hi = start_enc + len(ids) - R_enc
        if hi > lo:
            for g in range(lo, min(hi, total_enc_frames)):
                committed_ids.append(int(ids[g - start_enc]))
                commit_audio_t.append(end * 0.01)
            next_frame = min(hi, total_enc_frames)
        if end >= T:
            # final window: commit everything remaining (right guard waived at EOF)
            lo = next_frame
            hi = start_enc + len(ids)
            for g in range(lo, min(hi, total_enc_frames)):
                committed_ids.append(int(ids[g - start_enc]))
                commit_audio_t.append(end * 0.01)
            next_frame = min(hi, total_enc_frames)
            break
        start += S
    # CTC collapse
    pieces, prev = [], None
    for i in committed_ids:
        if i != prev and i != 256:
            pieces.append(tokens[1536 + i])
        prev = i
    text = "".join(pieces).replace("▁", " ").strip()
    # frame latencies: commit_audio_t[g] - frame_time[g]
    lats = [ct - (g * 0.04) for g, ct in enumerate(commit_audio_t)]
    return {
        "hyp": text, "compute_s": compute_s, "n_windows": n_windows,
        "replay_x": round(compute_s, 3),
        "lat_p50_s": round(float(np.percentile(lats, 50)), 3) if lats else None,
        "lat_p95_s": round(float(np.percentile(lats, 95)), 3) if lats else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default=str(HOME / "stt-research/data/bench/mucs"))
    ap.add_argument("--refs", default=str(HOME / "stt-research/data/bench/mucs_refs.json"))
    ap.add_argument("--tokens", default=str(HOME / "stt-research/models/parismita/tokens.txt"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--wav-file", default="", help="single wav override (long-form)")
    ap.add_argument("--window-s", type=float, default=12.0)
    ap.add_argument("--step-s", type=float, default=2.0)
    ap.add_argument("--left-s", type=float, default=2.0)
    ap.add_argument("--right-s", type=float, default=2.0)
    ap.add_argument("--norm-mode", choices=["window", "global", "frozen2s"], default="window")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    from frost.nemo_conformer import mel_frontend
    from frost.wer import corpus_wer, corpus_cer

    fb, window = load_frontend()
    tokens = [ln.split()[0] for ln in Path(args.tokens).read_text(encoding="utf-8").splitlines() if ln.strip()]
    refs_raw = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    if isinstance(refs_raw, dict):
        refs = {Path(args.wav_file).stem if args.wav_file else "long": refs_raw.get("text", "")}
    else:
        refs = {r["id"]: r["text"] for r in refs_raw}
    if args.wav_file:
        wavs = [Path(args.wav_file)]
    else:
        wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]

    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    W = int(args.window_s * 100)
    S = int(args.step_s * 100)
    L_enc = int(args.left_s / 0.04)
    R_enc = int(args.right_s / 0.04)

    rows, refs_l, hyps_l = [], [], []
    tot_compute = tot_audio = 0.0
    lat50, lat95 = [], []
    for wav in wavs:
        wave = torch.from_numpy(sf.read(str(wav), dtype="float32")[0])
        with torch.no_grad():
            raw = mel_frontend(wave, fb, window, normalize="none")
        frozen_stats = None
        if args.norm_mode == "frozen2s":
            seg0 = raw[:, :200]
            frozen_stats = (seg0.mean(dim=1, keepdim=True), seg0.std(dim=1, keepdim=True).clamp(min=1e-5))
        r = run_utt(sess, raw, args.norm_mode, W, S, L_enc, R_enc, tokens, frozen_stats)
        dur = len(wave) / 16000.0
        tot_compute += r["compute_s"]
        tot_audio += dur
        if r["lat_p50_s"] is not None:
            lat50.append(r["lat_p50_s"])
            lat95.append(r["lat_p95_s"])
        refs_l.append(refs.get(wav.stem, ""))
        hyps_l.append(r["hyp"])
        rows.append({"id": wav.stem, "audio_s": round(dur, 2), "ref": refs.get(wav.stem, ""), **r})
        print(f"[ctx] {wav.stem} hyp={r['hyp'][:50]!r}", flush=True)
        del wave, raw
        gc.collect()

    summary = {
        "config": {"window_s": args.window_s, "step_s": args.step_s, "left_s": args.left_s,
                   "right_s": args.right_s, "norm_mode": args.norm_mode, "n": len(rows)},
        "wer": round(corpus_wer(refs_l, hyps_l), 4), "cer": round(corpus_cer(refs_l, hyps_l), 4),
        "rtf": round(tot_compute / tot_audio, 4) if tot_audio else None,
        "compute_s": round(tot_compute, 1), "audio_s": round(tot_audio, 1),
        "lat_p50_s_median": round(float(np.median(lat50)), 3) if lat50 else None,
        "lat_p95_s_median": round(float(np.median(lat95)), 3) if lat95 else None,
    }
    print(f"[ctx] SUMMARY {summary}", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"evidence_status": "MEASURED-LOCAL (VM, sherpa graph, 1 thread)", "summary": summary, "rows": rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[ctx] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
