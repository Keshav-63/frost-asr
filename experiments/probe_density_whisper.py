#!/usr/bin/env python3
"""Phase-1 repair-density probe on a global-context encoder (Whisper).

For each utterance: run the encoder on mel prefix [:t] and on [:t+B]
(B = 320 ms of mel frames), then measure, per layer and per old encoder
position, relative-L2 and cosine change. Reports:
  * fraction of old positions changed beyond thresholds (relL2 > 1%, > 5%;
    cosine < 0.99), overall and binned by distance from the cut,
  * mean relL2 by distance bucket (near-cut vs far).

Interpretation: if change is dense/uniform across all history at deep
layers, sparse selective repair cannot work for this model class and
`frozen_reflow` fails its gate. If change concentrates near the cut,
a bounded repair horizon is plausible.

Encoder-only load keeps peak RSS bounded on the 842 MiB VM. Run tiny first:
  probe_density_whisper.py --model openai/whisper-tiny --limit 2
then base:
  probe_density_whisper.py --model openai/whisper-base --limit 5
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# Whisper log-mel constants (OpenAI whisper audio.py): 16kHz, n_fft 400,
# hop 160, win 400 (hann), 80 mels, log10 with clamp(min=1e-10)-8.
SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 80


def resample_to_16k(arr: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return arr
    import math

    g = math.gcd(int(sr), SR)
    up, down = SR // g, int(sr) // g
    try:
        from scipy.signal import resample_poly

        return resample_poly(arr, up, down).astype(np.float32)
    except ImportError:
        n_out = int(round(len(arr) * SR / sr))
        idx = np.linspace(0, len(arr) - 1, n_out)
        return np.interp(idx, np.arange(len(arr)), arr).astype(np.float32)


def log_mel(arr: np.ndarray, sr: int) -> torch.Tensor:
    arr = resample_to_16k(np.asarray(arr, dtype=np.float32), int(sr))
    sr = SR
    x = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    x = torch.nn.functional.pad(x.unsqueeze(0), (0, N_FFT // 2), mode="reflect").squeeze(0)
    window = torch.hann_window(N_FFT)
    stft = torch.stft(x, N_FFT, HOP, window=window, return_complex=True)
    mags = stft[..., :-1].abs() ** 2
    mel = _mel_filterbank()
    feats = torch.matmul(mel, mags)
    feats = torch.clamp(feats, min=1e-10).log10()
    feats = torch.maximum(feats, feats.max() - 8.0)
    return (feats + 4.0) / 4.0  # (80, T)


_MEL: torch.Tensor | None = None


def _mel_filterbank() -> torch.Tensor:
    global _MEL
    if _MEL is not None:
        return _MEL
    # Slaney-style mel bank matching OpenAI whisper's filters (no librosa dep).
    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        f_min, f_sp = 0.0, 200.0 / 3
        min_log_hz, min_log_mel = 1000.0, (1000 - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        hz = np.asarray(hz, dtype=float)
        out = np.empty_like(hz)
        lo = hz < min_log_hz
        out[lo] = (hz[lo] - f_min) / f_sp
        out[~lo] = min_log_mel + np.log(hz[~lo] / min_log_hz) / logstep
        return out

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        f_min, f_sp = 0.0, 200.0 / 3
        min_log_hz, min_log_mel = 1000.0, (1000 - f_min) / f_sp
        logstep = np.log(6.4) / 27.0
        mel = np.asarray(mel, dtype=float)
        out = np.empty_like(mel)
        lo = mel < min_log_mel
        out[lo] = f_min + f_sp * mel[lo]
        out[~lo] = min_log_hz * np.exp(logstep * (mel[~lo] - min_log_mel))
        return out

    n_fft = N_FFT
    fftfreqs = np.linspace(0, SR / 2, n_fft // 2 + 1)
    mel_min, mel_max = hz_to_mel(np.array([0.0]))[0], hz_to_mel(np.array([SR / 2]))[0]
    mels = np.linspace(mel_min, mel_max, N_MELS + 2)
    hz_points = mel_to_hz(mels)
    fb = np.zeros((N_MELS, len(fftfreqs)), dtype=np.float32)
    for i in range(N_MELS):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (fftfreqs - left) / max(center - left, 1e-9)
        down = (right - fftfreqs) / max(right - center, 1e-9)
        fb[i] = np.maximum(0, np.minimum(up, down)) * (2.0 / (right - left))
    _MEL = torch.from_numpy(fb)
    return _MEL


def load_encoder(model_name: str):
    """Load Whisper encoder only; returns (encoder, n_layers)."""
    from transformers import AutoModel

    print(f"[probe] loading {model_name} (encoder only) ...", flush=True)
    t0 = time.perf_counter()
    try:
        # transformers>=5 defaults to optional kernels; the CPU VM has none.
        full = AutoModel.from_pretrained(model_name, dtype=torch.float32,
                                         low_cpu_mem_usage=True, use_kernels=False)
    except TypeError:
        full = AutoModel.from_pretrained(model_name, dtype=torch.float32, low_cpu_mem_usage=True)
    # transformers WhisperModel exposes .encoder; be defensive about layout.
    enc = getattr(full, "encoder", None)
    if enc is None and hasattr(full, "model"):
        enc = getattr(full.model, "encoder", None)
    if enc is None:
        raise RuntimeError(f"no .encoder attribute on {type(full)}: {[a for a in dir(full) if not a.startswith('_')][:30]}")
    n_layers = len(enc.layers)
    # Drop decoder side to free memory before probing.
    for attr in ("decoder", "lm_head", "proj_out"):
        if hasattr(full, attr):
            try:
                delattr(full, attr)
            except Exception:
                pass
    if hasattr(full, "model"):
        for attr in ("decoder",):
            if hasattr(full.model, attr):
                try:
                    delattr(full.model, attr)
                except Exception:
                    pass
    gc.collect()
    print(f"[probe] encoder layers={n_layers} loaded in {time.perf_counter()-t0:.1f}s "
          f"peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB", flush=True)
    return enc, n_layers


BUCKETS = [(0, 5), (5, 15), (15, 40), (40, 100), (100, 10**9)]  # encoder-frame distance from cut


def _pad3000(seg: torch.Tensor, floor: float) -> torch.Tensor:
    """Whisper's fixed 30s window: pad mel to 3000 frames with the floor value
    (transformers v5 hard-requires length 3000; this matches zero-pad training)."""
    if seg.shape[1] >= 3000:
        return seg[:, :3000].unsqueeze(0)
    pad = torch.full((1, N_MELS, 3000 - seg.shape[1]), floor)
    return torch.cat([seg.unsqueeze(0), pad], dim=2)


def probe_one(enc, mel: torch.Tensor, cut_mel: int, append_mel: int, floor: float) -> list[dict]:
    """Compare hidden states of prefix [:cut] vs [:cut+append] (both 30s-padded)."""
    mel_a = _pad3000(mel[:, :cut_mel], floor)
    mel_b = _pad3000(mel[:, :cut_mel + append_mel], floor)
    n_old_enc = max(1, cut_mel // 2)  # encoder conv stride 2
    with torch.no_grad():
        out_a = enc(mel_a, output_hidden_states=True)
        out_b = enc(mel_b, output_hidden_states=True)
    ha, hb = out_a.hidden_states, out_b.hidden_states
    rows = []
    for layer, (a, b) in enumerate(zip(ha, hb)):
        n_old = min(n_old_enc, a[0].shape[0], b[0].shape[0])
        a0 = a[0, :n_old].float()  # only pre-cut encoder positions
        b0 = b[0, :n_old].float()
        denom = a0.norm(dim=-1).clamp(min=1e-9)
        rel = (a0 - b0).norm(dim=-1) / denom
        cos = torch.nn.functional.cosine_similarity(a0, b0, dim=-1)
        t_enc = n_old
        for lo, hi in BUCKETS:
            # distance from cut: position p is (t_enc-1-p) frames before cut
            idx = [p for p in range(t_enc) if lo <= (t_enc - 1 - p) < hi]
            if not idx:
                continue
            r = rel[idx]
            c = cos[idx]
            rows.append({
                "layer": layer, "bucket": f"{lo}-{hi if hi < 10**9 else '+'}",
                "n_pos": len(idx),
                "frac_rel_gt_1pct": round(float((r > 0.01).float().mean()), 4),
                "frac_rel_gt_5pct": round(float((r > 0.05).float().mean()), 4),
                "frac_cos_lt_099": round(float((c < 0.99).float().mean()), 4),
                "mean_rel": round(float(r.mean()), 5),
            })
    del out_a, out_b, ha, hb
    gc.collect()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--append-ms", type=int, default=320)
    ap.add_argument("--cut-frac", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)
    wavs = sorted(Path(args.wav_dir).glob("*.wav"))[: args.limit]
    if not wavs:
        raise SystemExit(f"no wavs in {args.wav_dir}")
    enc, n_layers = load_encoder(args.model)
    enc.eval()

    append_mel = int(args.append_ms / 10)  # 10ms hop -> 32 frames for 320ms
    all_rows = []
    for wav in wavs:
        arr, sr = sf.read(str(wav), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        mel = log_mel(arr, sr)
        cut = int(mel.shape[1] * args.cut_frac)
        cut = min(cut, mel.shape[1] - append_mel - 1)
        if cut < 100:
            print(f"[probe] skip {wav.name}: too short ({mel.shape[1]} mel frames)", flush=True)
            continue
        t0 = time.perf_counter()
        rows = probe_one(enc, mel, cut, append_mel, floor=float(mel.min()))
        dt = time.perf_counter() - t0
        for r in rows:
            r.update({"wav": wav.name, "cut_mel": cut, "append_mel": append_mel,
                      "mel_frames": int(mel.shape[1]), "probe_s": round(dt, 2)})
        all_rows.extend(rows)
        # headline: last layer, all-history bucket
        last = [r for r in rows if r["layer"] == n_layers]  # hidden_states includes embed = layers+1 entries max idx
        print(f"[probe] {wav.name} mel={mel.shape[1]} cut={cut} probe={dt:.1f}s "
              f"last-layer rows={last[:1]}", flush=True)
        del mel
        gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": args.model, "n_layers": n_layers, "append_ms": args.append_ms,
               "evidence_status": "MEASURED-LOCAL (VM, 1 thread)",
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               "rows": all_rows}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[probe] wrote {out_path} peakRSS={payload['peak_rss_mb']}MB rows={len(all_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
