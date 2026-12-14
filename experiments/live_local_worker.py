#!/usr/bin/env python3
"""TEMP PROTOTYPE (no repo edits): long-lived local worker for FrostASR.

Minimal viable core of frost-longlived-worker-design.md:
  * owns ONE FrostASR.from_en_vad_transducer engine (parakeet06b-v2,
    threads=2 by default), loaded once at boot;
  * stdin: text control lines + length-prefixed PCM frames
        HELLO proto=1
        START <sid> mode=<mode> [k=v ...]
        DATA <sid> <nbytes> LF <nbytes of int16le 16kHz mono PCM>
        STOP <sid>          (flush remainder + finalize, stays alive)
        ABORT <sid>
        PING [<nonce>]
        SHUTDOWN
    EOF on stdin == parent died -> exit 0 (session discarded, no FINAL).
  * stdout: tab-separated event lines, every session event carries sid
        WORKER_READY / READY / COMMIT / PROV / FINAL / ABORTED / DONE /
        ERROR / PONG / BYE
  * one_active session at a time; engine.create_session-equivalent per
    START (VAD-only cost). Per-session mode overrides use the design's
    Sec5.2 stopgap (direct EnglishVadSegmentSession(engine._rec, **ctx))
    because FrostASR.create_session() takes no overrides yet (Sec5.1 is
    the proper fix, not done here -- Temp only, no repo edits).
  * parser: os.read(0) byte buffer + HEADER/PAYLOAD sub-FSM (design
    Sec3.3); unrecoverable framing (bad_frame) -> exit 3 for parent respawn.

Run:  python live_local_worker.py [--fake]
      --fake uses a stub engine (protocol tests without the 0.6B load).
Env:  FROST_ASR_ROOT (default: Desktop\\frost-asr), FROST_06B_DIR,
      FROST_VAD, FROST_THREADS=2, FROST_MAX_SEG_S=20
"""
import gc
import os
import re
import sys
import time
from pathlib import Path

SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
HEADER_MAX = 4096
QUANTA = 3200  # bytes = 1600 samples = 100 ms @16k (as live_local_server.py)
DATA_MAX = 65536

# web_ui/server.py MODES (L41-45) as param dicts (design Sec5.1/9)
MODES = {
    "off": {"intra_commit": False},
    "gated6": {"intra_commit": True, "intra_min_seg_s": 6.0,
               "intra_agree": 2, "intra_guard_s": 1.28},
    "gated10": {"intra_commit": True, "intra_min_seg_s": 10.0,
                "intra_agree": 2, "intra_guard_s": 1.28},
}
OVERRIDE_TYPES = {
    "intra_commit": bool, "intra_min_seg_s": float, "intra_agree": int,
    "intra_guard_s": float, "max_seg_s": float, "pad_s": float,
    "min_silence_s": float, "min_speech_s": float, "threshold": float,
    "provisional_step_s": float, "provisional_min_s": float,
}


def log(*a):
    print("[worker]", *a, file=sys.stderr, flush=True)


def emit(line: str) -> None:
    data = (line + "\n").encode("utf-8", "replace")
    while data:
        n = os.write(1, data)
        data = data[n:]


def clean(text: str) -> str:
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def make_session(engine, overrides):
    """Real FrostASR: Sec5.2 stopgap (no repo edit). Fake engine: its own
    create_session(**overrides)."""
    if hasattr(engine, "_rec") and hasattr(engine, "_ctx"):
        from frost.vad_engine import EnglishVadSegmentSession
        ctx = {**engine._ctx, **overrides}
        return EnglishVadSegmentSession(engine._rec, **ctx)
    return engine.create_session(**overrides)


def parse_start_args(tokens):
    """tokens after START. Accepts: <sid> mode=<m> [k=v] | <sid> <mode> [k=v]
    | mode=<m> sid=<sid>. Returns (sid, mode, overrides) or raises ValueError."""
    sid, mode, extra = None, None, {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k == "mode":
                mode = v
            elif k == "sid":
                sid = v
            else:
                extra[k] = v
        elif sid is None:
            sid = tok
        elif mode is None:
            mode = tok
        else:
            raise ValueError(f"unexpected token {tok!r}")
    if sid is None or not SID_RE.match(sid):
        raise ValueError("bad sid")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    overrides = dict(MODES[mode])
    for k, v in extra.items():
        typ = OVERRIDE_TYPES.get(k)
        if typ is None:
            raise ValueError(f"unknown param {k!r}")
        try:
            overrides[k] = typ(v) if typ is not bool else v.lower() in ("1", "true", "on")
        except ValueError:
            raise ValueError(f"bad value for {k}: {v!r}") from None
    if not (1 <= int(overrides.get("intra_agree", 2)) <= 10):
        raise ValueError("intra_agree out of range")
    if not (0.0 <= float(overrides.get("intra_min_seg_s", 6.0)) <= 60.0):
        raise ValueError("intra_min_seg_s out of range")
    return sid, mode, overrides


def run(engine) -> int:
    emit("WORKER_READY\tproto=1")
    session = None
    sid = None
    mode = None
    seq = 0
    pending = bytearray()
    buf = bytearray()
    payload_left = None  # None=HEADER state, else PAYLOAD(n) remaining

    def emit_events(events, for_sid):
        nonlocal seq
        for ev in events:
            seq += 1
            tag = "COMMIT" if ev.stability == "committed" else "PROV"
            emit(f"{tag}\t{for_sid}\t{seq}\t{clean(ev.text)}")

    def discard(gc_collect=True):
        nonlocal session, sid, mode, seq, pending
        session, sid, mode, seq, pending = None, None, None, 0, bytearray()
        if gc_collect:
            gc.collect()  # design Sec4: GC only on ABORT/ERROR discard paths

    def push_quanta(force_remainder=False):
        """Push 100ms quanta from pending; returns False if session died."""
        import numpy as np
        while len(pending) >= QUANTA:
            arr = np.frombuffer(bytes(pending[:QUANTA]), dtype=np.int16).astype(np.float32) / 32768.0
            del pending[:QUANTA]
            try:
                emit_events(session.push_audio(arr, 16000), sid)
            except Exception as e:  # noqa: BLE001
                log(f"decode_failed sid={sid}: {e!r}")
                emit(f"ERROR\t{sid}\tdecode_failed\t{clean(str(e))}")
                emit(f"DONE\t{sid}")
                discard()
                return False
        if force_remainder and session is not None and len(pending) >= 2:
            if len(pending) % 2:
                del pending[-1:]
            arr = np.frombuffer(bytes(pending), np.int16).astype(np.float32) / 32768.0
            pending.clear()
            try:
                emit_events(session.push_audio(arr, 16000), sid)
            except Exception as e:  # noqa: BLE001
                log(f"decode_failed(remainder) sid={sid}: {e!r}")
                emit(f"ERROR\t{sid}\tdecode_failed\t{clean(str(e))}")
                emit(f"DONE\t{sid}")
                discard()
                return False
        return True

    while True:
        chunk = os.read(0, 65536)
        if not chunk:
            log("stdin EOF -> exit (session discarded:", sid, ")")
            return 0
        buf += chunk
        while True:
            if payload_left is None:  # HEADER
                idx = buf.find(b"\n")
                if idx < 0:
                    if len(buf) > HEADER_MAX:
                        log("bad_frame: oversized header -> exit 3")
                        emit("ERROR\t-\tbad_frame\toversized header")
                        return 3
                    break
                line = bytes(buf[:idx]).strip().decode("utf-8", "replace")
                del buf[:idx + 1]
                if not line:
                    continue
                parts = line.split()
                verb = parts[0]
                if verb == "HELLO":
                    if "proto=1" in parts[1:]:
                        emit("WORKER_READY\tproto=1")
                    else:
                        emit("ERROR\t-\tbad_command\tproto mismatch")
                elif verb == "PING":
                    emit(f"PONG\t{parts[1] if len(parts) > 1 else '-'}")
                elif verb == "SHUTDOWN":
                    emit("BYE")
                    log("SHUTDOWN -> exit 0")
                    return 0
                elif verb == "START":
                    try:
                        new_sid, new_mode, overrides = parse_start_args(parts[1:])
                    except ValueError as e:
                        emit(f"ERROR\t-\tbad_start\t{clean(str(e))}")
                        continue
                    if session is not None:
                        emit(f"ERROR\t{new_sid}\tbusy\tactive={sid}")
                        continue
                    t0 = time.perf_counter()
                    try:
                        session = make_session(engine, overrides)
                    except Exception as e:  # noqa: BLE001
                        log(f"session_create_failed sid={new_sid}: {e!r}")
                        emit(f"ERROR\t{new_sid}\tsession_create_failed\t{clean(str(e))}")
                        session, sid = None, None
                        continue
                    sid, mode, seq = new_sid, new_mode, 0
                    log(f"sid={sid} mode={mode} create_session="
                        f"{(time.perf_counter() - t0) * 1000:.1f}ms intra_commit="
                        f"{getattr(session, '_intra_commit', '?')}")
                    emit(f"READY\t{sid}\t{mode}")
                elif verb == "DATA":
                    # DATA <sid> <nbytes>
                    try:
                        d_sid, nbytes = parts[1], int(parts[2])
                    except Exception:  # noqa: BLE001
                        log("bad_frame: unparseable DATA header -> exit 3")
                        emit("ERROR\t-\tbad_frame\tbad DATA header")
                        return 3
                    if nbytes < 2 or nbytes > DATA_MAX or nbytes % 2:
                        log(f"bad_frame: nbytes={nbytes} -> exit 3")
                        emit(f"ERROR\t{d_sid}\tbad_frame\tnbytes={nbytes}")
                        return 3
                    payload_left = nbytes
                    if session is None or d_sid != sid:
                        emit(f"ERROR\t{d_sid}\tunknown_session\tno active session")
                    # payload bytes consumed (and dropped if sid mismatch)
                    # by the PAYLOAD state via trusted countdown
                elif verb == "STOP":
                    stop_sid = parts[1] if len(parts) > 1 else "-"
                    if session is None or stop_sid != sid:
                        emit(f"ERROR\t{stop_sid}\tunknown_session\tno active session")
                        continue
                    cur_sid = sid
                    t0 = time.perf_counter()
                    if push_quanta(force_remainder=True) and session is not None:
                        try:
                            final = session.finalize()
                            seq += 1
                            emit(f"FINAL\t{cur_sid}\t{seq}\t{clean(final.committed_text)}")
                            log(f"sid={cur_sid} finalize+flush="
                                f"{(time.perf_counter() - t0) * 1000:.1f}ms")
                        except Exception as e:  # noqa: BLE001
                            log(f"finalize_failed sid={cur_sid}: {e!r}")
                            emit(f"ERROR\t{cur_sid}\tfinalize_failed\t{clean(str(e))}")
                    emit(f"DONE\t{cur_sid}")
                    discard(gc_collect=False)
                elif verb == "ABORT":
                    ab_sid = parts[1] if len(parts) > 1 else "-"
                    if session is None or ab_sid != sid:
                        emit(f"ERROR\t{ab_sid}\tunknown_session\tno active session")
                        continue
                    seq += 1
                    emit(f"ABORTED\t{ab_sid}\t{seq}")
                    emit(f"DONE\t{ab_sid}")
                    discard()
                else:
                    emit(f"ERROR\t-\tbad_command\t{clean(verb)}")
            else:  # PAYLOAD(payload_left)
                if not buf:
                    break
                take = min(payload_left, len(buf))
                if session is not None:
                    pending += buf[:take]
                    del buf[:take]
                    payload_left -= take
                    if payload_left == 0:
                        payload_left = None
                    push_quanta()  # may discard session; rest of payload drops
                else:
                    del buf[:take]  # unknown_session: skip by trusted length
                    payload_left -= take
                    if payload_left == 0:
                        payload_left = None


# ---------------- fake engine (--fake): protocol tests, no model load ------
class _Ev:
    def __init__(self, stability, text):
        self.stability, self.text = stability, text


class _FakeSession:
    def __init__(self, overrides):
        self.overrides = overrides
        self._n = 0
        self._prov_sent = False
        self._intra_commit = overrides.get("intra_commit", True)

    def push_audio(self, arr, sr=16000):
        self._n += len(arr)
        if self._n >= 9600 and not self._prov_sent:
            self._prov_sent = True
            return [_Ev("provisional", "fake provisional words")]
        return []

    def finalize(self):
        class R:  # noqa: N801
            committed_text = "fake final text"
        return R()


class _FakeEngine:
    def create_session(self, **overrides):
        return _FakeSession(overrides)


def build_engine():
    root = Path(os.environ.get("FROST_ASR_ROOT",
                               r"C:\Users\Keshav suthar\Desktop\frost-asr"))
    sys.path.insert(0, str(root))
    mdir = Path(os.environ.get("FROST_06B_DIR", str(root / "models-native/parakeet06b-v2")))
    vad = os.environ.get("FROST_VAD", str(root / "models-native/silero_vad_v5.onnx"))
    threads = int(os.environ.get("FROST_THREADS", "2"))
    from frost import FrostASR
    t0 = time.perf_counter()
    engine = FrostASR.from_en_vad_transducer(
        str(mdir / "encoder.int8.onnx"), str(mdir / "decoder.int8.onnx"),
        str(mdir / "joiner.int8.onnx"), str(mdir / "tokens.txt"), vad,
        threads=threads, min_silence_s=0.5, pad_s=0.4,
        max_seg_s=float(os.environ.get("FROST_MAX_SEG_S", "20.0")),
        intra_commit=True, intra_min_seg_s=6.0, intra_agree=2,
        intra_guard_s=1.28, feature_dim=128, model_type="nemo_transducer")
    log(f"engine loaded in {time.perf_counter() - t0:.2f}s threads={threads}")
    return engine


def main() -> int:
    if "--fake" in sys.argv:
        return run(_FakeEngine())
    return run(build_engine())


if __name__ == "__main__":
    raise SystemExit(main())
