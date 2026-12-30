#!/usr/bin/env python3
"""Local live-mic client for the FrostASR streaming demo (English).

Mic (this PC) -> SSH stdin pipe -> FrostASR windowed session on the VM over
the OFFLINE English model (our Frost buffered streaming conversion, not a
native streaming model) -> COMMIT/PROV lines printed live here.

Usage (speak after READY; Ctrl+C to stop and finalize):
  python scripts/mic_client.py

Test without mic (file through the same live pipeline):
  python scripts/mic_client.py --wav path/to/english.wav [--realtime]
"""
import argparse
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

CHUNK_SAMPLES = 5120  # 320 ms @ 16 kHz


def spawn_server(script: str = "live_envad_server.py") -> subprocess.Popen:
    key = str(Path.home() / ".ssh" / "keshav-dev-vm_key.pem")
    remote = ("cd ~/frost-asr && PYTHONPATH=$HOME/frost-asr "
              f"~/stt-research/venv/bin/python experiments/{script}")
    return subprocess.Popen(
        ["ssh", "-i", key, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
         "keshav@20.2.88.156", remote],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0)


TOKEN_DELAY_S = 0.025  # visual token-by-token drip for appended provisional words


def _resample_to_16k(x: np.ndarray, sr_in: int, n_out: int | None = None) -> np.ndarray:
    """Band-limited resample to 16 kHz (soxr/scipy only; silent linear interp disabled)."""
    from frost.stream.audio_ingest import resample_offline_16k

    if sr_in == 16000 or len(x) == 0:
        return x if n_out is None else x[:n_out]
    y = resample_offline_16k(x, int(sr_in), target_sr=16000)
    if n_out is None:
        return y
    if len(y) < n_out:
        y = np.pad(y, (0, n_out - len(y)))
    return y[:n_out]


def reader_thread(proc: subprocess.Popen, itn: bool = False) -> None:
    """Chat-style live rendering (Claude/Codex STT-button pattern).

    COMMIT lines are permanent (printed once). The provisional is ONE live
    line redrawn in place on every server snapshot: new words drip in
    token-by-token, revisions overwrite the same line (carriage-return +
    clear-to-EOL) instead of appending repeated full texts to scrollback.
    Long provisionals show a tail view (last terminal-width chars); the
    full text becomes permanent at COMMIT."""
    import shutil

    assert proc.stdout is not None
    prev_snapshot: list[str] = []  # last raw server snapshot (segment-local)
    anchored: list[str] = []       # words seen identical in 2 consecutive snapshots:
    displayed: list[str] = []      # displayed prefix NEVER revises until COMMIT
    line_open = False  # provisional live line currently on screen

    prev_len = 0

    def render(shown_words: list[str]) -> None:
        nonlocal line_open, prev_len
        width = shutil.get_terminal_size((80, 20)).columns
        line = "    " + " ".join(shown_words)
        if len(line) > width - 1:
            line = "..." + line[-(width - 4):]  # tail view, ASCII-safe
        # Plain carriage-return redraw + space padding (no ANSI escapes):
        # works in classic PowerShell/conhost as well as Windows Terminal.
        pad = " " * max(0, prev_len - len(line))
        sys.stdout.write("\r" + line + pad)
        sys.stdout.flush()
        prev_len = max(prev_len, len(line))
        line_open = True

    def end_line() -> None:
        nonlocal line_open, prev_len
        if line_open:
            print(flush=True)
            line_open = False
            prev_len = 0

    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        ts = time.strftime("%H:%M:%S")
        if line.startswith("COMMIT"):
            end_line()
            print(f"[{ts}] *** COMMIT *** {line[7:].strip()}", flush=True)
            prev_snapshot = []
            anchored = []
            displayed = []
        elif line.startswith("PROV"):
            payload = line[5:].strip()
            if not payload:
                continue
            words = payload.split()
            # Stable-prefix display anchor: segment re-decodes flip early
            # words snapshot-to-snapshot (offline model has no prefix
            # training); freezing the twice-confirmed prefix makes the live
            # line append-only except for the revisable tail, like a native
            # streaming recognizer. COMMIT remains the authoritative text.
            k = 0
            while k < min(len(words), len(prev_snapshot)) and words[k] == prev_snapshot[k]:
                k += 1
            if k > len(anchored) and words[:len(anchored)] == anchored:
                anchored = words[:k]
            prev_snapshot = words
            show = anchored + words[len(anchored):] if len(words) > len(anchored) else list(anchored)
            k2 = 0
            while k2 < min(len(show), len(displayed)) and show[k2] == displayed[k2]:
                k2 += 1
            if len(show) <= k2:
                render(show)  # pure shrink/revision of the tail: redraw once
            else:
                for i in range(k2, len(show)):
                    render(show[:i + 1])  # token-by-token in-place drip
                    time.sleep(TOKEN_DELAY_S)
            displayed = show
        elif line.startswith("FINAL"):
            end_line()
            print(f"[{ts}] FINAL: {line[6:]}", flush=True)
            if itn:
                from frost.view.itn import itn_view

                print(f"[{ts}] FINAL-ITN: {itn_view(line[6:].strip())}", flush=True)
        else:
            end_line()
            print(f"[{ts}] {line}", flush=True)
    end_line()


HEADSET_PATTERNS = [
    (("ptron", "ptr"), 100),
    (("headset",), 80),
    (("hands-free", "hands free"), 70),
    (("hands",), 60),
    (("bluetooth", "hfp"), 50),
    (("tws", "buds", "headphone"), 40),
]


def _headset_score(name_low: str) -> int:
    return max((s for pats, s in HEADSET_PATTERNS if any(p in name_low for p in pats)), default=0)


def _enumerate_inputs(sd):
    apis = sd.query_hostapis()
    default_idx = sd.default.device[0]
    out = []
    for d in sd.query_devices():
        if d["max_input_channels"] <= 0:
            continue
        e = dict(d)
        e["hostapi_name"] = apis[d["hostapi"]]["name"]
        hl = e["hostapi_name"].lower()
        e["is_wasapi"] = "wasapi" in hl
        e["is_mme"] = "mme" in hl
        e["is_16k"] = int(round(d["default_samplerate"])) == 16000
        e["is_default"] = d["index"] == default_idx
        e["headset_score"] = _headset_score(d["name"].lower())
        e["triple"] = (d["name"].strip().lower(), hl, int(round(d["default_samplerate"])))
        out.append(e)
    return out


def _rank_inputs(sd, explicit_index: int = -1, name_hint: str = "") -> list[dict]:
    """Ordered mic candidates: name-hint > explicit index > WASAPI-16k headset
    > WASAPI headset > MME headset > other headset > system default.
    Device indices are unstable across enumerations — callers must not trust
    a persisted index; resolve by triple at open time (_refresh_index)."""
    devs = _enumerate_inputs(sd)
    print("  input devices:")
    for e in devs:
        flags = (" <-- DEFAULT" if e["is_default"] else "") + \
                (f" <-- HEADSET score={e['headset_score']}" if e["headset_score"] else "")
        print(f"  input[{e['index']}] {e['name']} hostapi={e['hostapi_name']} "
              f"sr={e['default_samplerate']:.0f} in={e['max_input_channels']}{flags}", flush=True)

    def tier(e):
        # WASAPI headset@16k first (pTron proven); a non-headset WASAPI endpoint
        # can be a dead/gated duplicate of the same physical mic (measured on
        # this machine: WASAPI array RMS~0 while speaking, MME array captures),
        # so generic WASAPI ranks BELOW the proven MME system default.
        if e["is_wasapi"] and e["is_16k"] and e["headset_score"] > 0:
            return 1
        if e["is_wasapi"] and e["headset_score"] > 0:
            return 2
        if e["is_mme"] and e["headset_score"] > 0:
            return 3
        if e["is_default"]:
            return 4
        if e["headset_score"] > 0:
            return 5
        return 6

    def key(e):
        return (tier(e), -e["headset_score"], 0 if e["is_16k"] else 1, e["index"])

    ranked: list[dict] = []
    if name_hint:
        hits = sorted((e for e in devs if name_hint.lower() in e["name"].lower()), key=key)
        if hits:
            ranked += hits
        else:
            print(f"  [mic] WARNING: no device matches --device-name={name_hint!r}; falling back to auto", flush=True)
    if explicit_index >= 0:
        hit = next((e for e in devs if e["index"] == explicit_index), None)
        if hit:
            ranked.insert(0, hit)
            print(f"  [mic] WARNING: --device {explicit_index} resolved to name={hit['name']!r} "
                  f"hostapi={hit['hostapi_name']!r} sr={hit['default_samplerate']:.0f}; "
                  f"indices are unstable — prefer --device-name or auto", flush=True)
        else:
            print(f"  [mic] WARNING: --device {explicit_index} is not a valid input; falling back to auto", flush=True)
    ranked += sorted((e for e in devs if e["headset_score"] > 0), key=key)
    ranked += [e for e in devs if e["is_default"]]
    seen, uniq = set(), []
    for e in ranked:
        if e["index"] not in seen:
            seen.add(e["index"])
            uniq.append(e)
    return uniq


def _refresh_index(sd, chosen: dict) -> int:
    for e in _enumerate_inputs(sd):
        if e["triple"] == chosen["triple"]:
            return e["index"]
    print(f"  [mic] WARNING: chosen device triple {chosen['triple']} vanished; using stale index {chosen['index']}", flush=True)
    return chosen["index"]


def stream_mic(proc: subprocess.Popen, device, seconds: float, record_out: str = "",
               fixed_gain: float = 1.0) -> None:
    import sounddevice as sd

    idx = device
    if isinstance(device, dict):
        idx = _refresh_index(sd, device)
        print(f"  [mic] opening input[{idx}] {device['name']!r} hostapi={device['hostapi_name']} "
              f"native_sr={device['default_samplerate']:.0f}", flush=True)
    print("Opening microphone... speak now (Ctrl+C to stop).", flush=True)
    t0 = time.time()
    recorded = []
    n = 0
    ema_rms = 0.0          # smoothed level for slow AGC (no per-chunk pumping)
    quiet_chunks = 0       # hangover counter: gate only after ~1 s of quiet
    # Capture at the device's NATIVE rate/channels (WASAPI rejects arbitrary
    # rates, PaError -9997) and resample/downmix to 16 kHz mono locally.
    dev_info = sd.query_devices(idx) if idx is not None else sd.query_devices(kind="input")
    sr_in = int(dev_info["default_samplerate"]) or 16000
    ch_in = int(dev_info["max_input_channels"]) or 1
    # 100 ms capture blocks (was 320 ms): cuts capture quantization ~3x;
    # measured transport audit — server/session are chunk-size agnostic.
    mic_block = 1600
    block_native = max(1, int(round(mic_block * sr_in / 16000)))
    print(f"  [mic] capture native_sr={sr_in} channels={ch_in} block_native={block_native}", flush=True)
    from frost.stream.audio_ingest import StreamingResampler16k, downmix_stereo_safe

    resampler = StreamingResampler16k(sr_in, target_sr=16000) if sr_in != 16000 else None
    warned_ch = False
    try:
        with sd.InputStream(samplerate=sr_in, channels=ch_in, dtype="int16",
                            device=idx, blocksize=block_native) as stream:
            print(f"  [mic] stream open: actual_sr={stream.samplerate}", flush=True)
            while True:
                if seconds > 0 and time.time() - t0 > seconds:
                    break
                data, _ = stream.read(block_native)
                arr = np.asarray(data, dtype=np.float32)
                x_mono, dm_info = downmix_stereo_safe(arr.reshape(-1, ch_in) if arr.size else arr.ravel())
                if dm_info.get("warning") and not warned_ch:
                    warned_ch = True
                    print(f"  [mic] WARNING: {dm_info['warning']}", file=sys.stderr, flush=True)
                x = resampler.process(x_mono) if resampler is not None else x_mono
                if len(x) == 0:
                    continue
                rms = float(np.sqrt(np.mean(x ** 2)))
                n += 1
                ema_rms = rms if n == 1 else 0.9 * ema_rms + 0.1 * rms
                quiet_chunks = quiet_chunks + 1 if rms < 40.0 else 0
                gain = fixed_gain
                out = np.clip(x * gain, -32767, 32767).astype(np.int16)
                if n <= 3 or n % 50 == 1:
                    sent_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
                    clip = float(np.mean(np.abs(out) >= 32767)) * 100.0
                    print(f"  [mic] rms={rms:.0f} ema={ema_rms:.0f} gain=x{gain:.1f} sent_rms={sent_rms:.0f} clip={clip:.1f}%"
                          f"{' (quiet)' if quiet_chunks >= 4 else ''}{' CLIPPING!' if clip > 1.0 else ''}",
                          file=sys.stderr, flush=True)
                if record_out:
                    recorded.append(out.copy())
                proc.stdin.write(out.tobytes())
                proc.stdin.flush()
    except KeyboardInterrupt:
        pass
    if resampler is not None:
        tail = resampler.flush()
        if len(tail):
            out_tail = np.clip(tail * fixed_gain, -32767, 32767).astype(np.int16)
            if record_out:
                recorded.append(out_tail.copy())
            proc.stdin.write(out_tail.tobytes())
            proc.stdin.flush()
    if record_out and recorded:
        audio = np.concatenate(recorded)
        with wave.open(record_out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(audio.tobytes())
        print(f"  [mic] saved sent audio -> {record_out} ({len(audio)/16000:.1f}s)", flush=True)


def stream_wav(proc: subprocess.Popen, wav_path: str, realtime: bool) -> None:
    from frost.stream.audio_ingest import downmix_stereo_safe, resample_offline_16k

    with wave.open(wav_path, "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        raw = w.readframes(n)
    x_i16 = np.frombuffer(raw, dtype=np.int16)
    x_f32 = x_i16.astype(np.float32)
    if ch > 1:
        x_f32, dm_info = downmix_stereo_safe(x_f32.reshape(-1, ch))
        if dm_info.get("warning"):
            print(f"  [wav] WARNING: {dm_info['warning']}", file=sys.stderr, flush=True)
    if sr != 16000:
        x_f32 = resample_offline_16k(x_f32, int(sr), target_sr=16000)
    x = np.clip(np.rint(x_f32), -32768, 32767).astype(np.int16)
    print(f"Streaming wav {wav_path} ({len(x)/16000:.1f}s) through Frost session...", flush=True)
    for i in range(0, len(x), CHUNK_SAMPLES):
        chunk = x[i:i + CHUNK_SAMPLES]
        if len(chunk) < CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
        proc.stdin.write(chunk.astype(np.int16).tobytes())
        proc.stdin.flush()
        if realtime:
            time.sleep(CHUNK_SAMPLES / 16000.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="", help="test mode: stream this wav instead of mic")
    ap.add_argument("--realtime", action="store_true", help="wav mode: pace chunks in real time")
    ap.add_argument("--seconds", type=float, default=0.0, help="mic mode: stop after N seconds (0=until Ctrl+C)")
    ap.add_argument("--device", type=int, default=-1, help="sounddevice input index (-1=auto-select headset WASAPI 16k > default)")
    ap.add_argument("--device-name", default="", help="substring of device name, case-insensitive (e.g. 'pTron')")
    ap.add_argument("--record-out", default="", help="mic mode: save exactly-sent audio to this wav (diagnosis)")
    ap.add_argument("--gain", type=float, default=1.0, help="mic mode: FIXED gain (no AGC; default 1.0 — per-feature norm cancels level, gain only clips)")
    ap.add_argument("--itn", action="store_true", help="also print ITN view of FINAL (numbers/units; committed text unchanged)")
    ap.add_argument("--server", choices=["v2", "envad", "windowed"], default="envad",
                    help="VM session: envad=VAD-segments (production default, H2 fallback), v2=stream_v2 grid+fusion (experimental), windowed=prefix re-decode")
    args = ap.parse_args()

    chosen = None
    if not args.wav:
        try:
            import sounddevice as _sd

            cands = _rank_inputs(_sd, args.device, args.device_name)
            chosen = cands[0] if cands else None
            if chosen is not None:
                print(f"  [mic] selected input[{chosen['index']}] {chosen['name']!r} "
                      f"hostapi={chosen['hostapi_name']} sr={chosen['default_samplerate']:.0f}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  [mic] device auto-select failed ({e}); falling back to index/default", flush=True)
    proc = spawn_server({"v2": "live_v2_server.py", "envad": "live_envad_server.py",
                         "windowed": "live_windowed_server.py"}[args.server])
    t = threading.Thread(target=reader_thread, args=(proc,), kwargs={"itn": args.itn}, daemon=True)
    t.start()
    try:
        if args.wav:
            stream_wav(proc, args.wav, args.realtime)
        else:
            stream_mic(proc, chosen if chosen is not None else (None if args.device < 0 else args.device),
                       args.seconds, record_out=args.record_out, fixed_gain=args.gain)
    except KeyboardInterrupt:
        print("\nStopping — finalizing session...", flush=True)
    finally:
        try:
            if proc.stdin:
                proc.stdin.close()
        except BrokenPipeError:
            pass
    t.join(timeout=180)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    return proc.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
