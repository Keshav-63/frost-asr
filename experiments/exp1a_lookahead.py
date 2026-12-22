#!/usr/bin/env python3
"""Exp 1A - Free lookahead-row speculative decode + clean-spine horizon curve WER(h).

For a single U24 pass (Q=16, A=24, E=40, L=W=128, running normalizer) we capture the full
``E``-row encoder output of every chunk without changing defaults (``LookaheadEncoder``
subclasses ``StatefulParakeetEncoder`` and overrides only ``_io_run`` to copy the graph output
before the IOBinding buffer is reused).  After committing core rows 0..15 with IncrementalTDT:

    z_core = tdt.snapshot_state()
    spec   = tdt.feed(full[16:40])          # timed (extra decode ms/chunk)
    tdt.restore_state(z_core)

Each speculative token records its local frame ``j in [16..39]`` and horizon ``h = 39 - j``
(``T_new - 1 - j`` for tail chunks).  Metrics:
  * ``WER(h)`` for h in {0,2,4,6,8,12,16,20,23}: full-utterance transcript tiled by frame
    ownership; for each committed core chunk, tokens are taken from the *earliest* earlier
    chunk's speculative stream whose tokens satisfy ``j <= T_new - 1 - h`` (horizon >= h) and
    whose global frame lies in the core segment; uncovered frames use the committed core
    tokens.  h>=24 is the committed U24 transcript; h=8 replaces every chunk's core tokens with
    the previous chunk's lookahead rows 16..31; h<8 additionally allows lookahead rows 32..39-h
    from two chunks earlier (earliest free preview).
  * token survival (LCS match rate) of speculative tokens with horizon >= h against the
    committed spine token stream and against the next chunk's committed tokens (optional
    whole-file offline transcript with --with-offline).
  * extra speculative decode ms/chunk.

Datasets: ``libri90`` + ``long27`` + ``tv`` (raw log-mels computed from cached audio/parquet,
cached under wave15/rawmels_*.npz), ``monsoon6`` (requires Temp/opencode/monsoon; verified absent
on 2026-12-23 -> clear error), ``canaries`` (12-clip gate) and ``sample282`` (cached
RunningNormalizer mels in wave12/sample282_runmels.npz).  No full benchmark is launched here;
the CLI supports checkpoint/resume and the mandatory §8.3 JSON schema.

Minimal upstream 2-line patch for stateful_encoder.py (optional; this file does NOT edit it):
  1. add ``lookahead_frames: Optional[np.ndarray] = None`` to ``ChunkResult``;
  2. in ``_run_chunk`` after ``frames = np.ascontiguousarray(out[0, :, :core].T)`` add
     ``lookahead_frames = np.ascontiguousarray(out[0, :, core:E].T) if E > core else np.zeros((0, ENC_DIM), dtype=np.float32)``
     and pass ``lookahead_frames=lookahead_frames`` to the ``ChunkResult(...)`` constructor.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE15 = TMP / "wave15"
HEAVY_LOCK = TMP / "heavy_eval.lock"

from frost.stream import stateful_encoder as se  # noqa: E402

HORIZONS_1A = (0, 2, 4, 6, 8, 12, 16, 20, 23)
CANARY_12 = (
    "known:1008", "known:1533", "known:1701", "known:567",
    "known:1029", "known:1455", "known:1790", "known:258",
    "test-clean_long:319", "test-other_long:354", "test-other:2702", "test-clean:1630",
)


# ---------------------------------------------------------------------------
# text / WER / token helpers
# ---------------------------------------------------------------------------
def get_whisper_normalizer():
    """Whisper EnglishTextNormalizer (legacy Whisper proxy scorer) or None if unavailable."""
    try:
        nr = ROOT / "experiments" / "whisper_normalizer"
        if nr.exists() and str(nr) not in sys.path:
            sys.path.insert(0, str(nr))
        from normalizer.normalizer import EnglishTextNormalizer
        return EnglishTextNormalizer()
    except Exception:  # noqa: BLE001
        return None


def _norm_text(wn, text: str) -> str:
    if wn is not None:
        try:
            return wn(text or "")
        except Exception:  # noqa: BLE001
            pass
    return " ".join((text or "").lower().split())


def wer_counts(ref: str, hyp: str, wn=None) -> dict:
    """Whisper-proxy word edits/words for one utterance (penalty=0; sentences with 0 ref words skipped)."""
    r = _norm_text(wn, ref).split()
    h = _norm_text(wn, hyp).split()
    from frost.wer import _edit_distance
    edits = int(_edit_distance(r, h))
    words = len(r)
    penalty = len(h) if words == 0 else 0
    return {"edits": edits, "words": words, "penalty": penalty, "wer": (round(edits / words, 6) if words else None)}


def lcs_length(a: Sequence, b: Sequence) -> int:
    """Bit-parallel LCS length (Hyyro / Allison-Dix); exact for token id sequences."""
    if not a or not b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    masks: dict = {}
    for i, x in enumerate(a):
        masks[x] = masks.get(x, 0) | (1 << i)
    row = 0
    full = (1 << len(a)) - 1
    for x in b:
        m = masks.get(x, 0)
        if m:
            u = row | m
            row = u & ~(u - ((row << 1) | 1)) & full
    return int(row).bit_count()


# ---------------------------------------------------------------------------
# heavy_eval.lock (mkdir lock, 5 s poll, stale 15 min, 30 s heartbeat)
# ---------------------------------------------------------------------------
class HeavyLock:
    def __init__(self, path: Path = HEAVY_LOCK, *, poll_s: float = 5.0, stale_s: float = 900.0,
                 heartbeat_s: float = 30.0, max_wait_s: Optional[float] = None, verbose: bool = True):
        self.path, self.poll_s, self.stale_s, self.heartbeat_s = Path(path), float(poll_s), float(stale_s), float(heartbeat_s)
        self.max_wait_s = max_wait_s
        self.verbose = bool(verbose)
        self.wait_s = 0.0
        self._stop = None
        self._thread = None
        self._acq = False

    def _beat(self):
        while self._stop is not None and not self._stop.wait(self.heartbeat_s):
            try:
                os.utime(self.path, None)
            except OSError:
                pass

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                os.mkdir(self.path)
                self._acq = True
                break
            except FileExistsError:
                pass
            except OSError:
                time.sleep(0.1)
                continue
            try:
                age = time.time() - os.stat(self.path).st_mtime
            except FileNotFoundError:
                continue
            if age > self.stale_s:
                try:
                    if self.path.is_dir():
                        os.rmdir(self.path)
                    else:
                        self.path.unlink()
                    continue
                except OSError:
                    pass
            if self.max_wait_s is not None and (time.time() - t0) > self.max_wait_s:
                raise TimeoutError(f"heavy_eval.lock busy for > {self.max_wait_s:.0f}s")
            time.sleep(self.poll_s)
        self.wait_s = time.time() - t0
        if self.verbose:
            print(f"[lock] acquired after {self.wait_s:.1f}s", flush=True)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._stop is not None:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._acq:
            try:
                os.rmdir(self.path)
            except OSError:
                pass
            self._acq = False
        if self.verbose:
            print("[lock] released", flush=True)
        return False


# ---------------------------------------------------------------------------
# datasets (raw log-mels; cached under wave15/rawmels_*.npz)
# ---------------------------------------------------------------------------
def _libri_dir() -> Path:
    for cand in (TMP / "librispeech", Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "opencode" / "librispeech"):
        if (cand / "test.clean.parquet").exists():
            return cand
    raise FileNotFoundError("LibriSpeech parquet dir not found (expected Temp/opencode/librispeech/test.clean.parquet)")


def _parquet_rows(split: str, wanted_idxs) -> dict:
    import pyarrow.parquet as pq
    import soundfile as sf
    fname = {"test-clean": "test.clean.parquet", "test-other": "test.other.parquet"}[split]
    wanted = set(int(i) for i in wanted_idxs)
    if not wanted:
        return {}
    pf = pq.ParquetFile(_libri_dir() / fname)
    out, g = {}, 0
    for batch in pf.iter_batches(batch_size=8, columns=["audio", "text"]):
        texts = batch.column("text").to_pylist()
        audios = batch.column("audio").to_pylist()
        for j, t in enumerate(texts):
            gi = g + j
            if gi in wanted:
                raw_a = audios[j]
                b = raw_a["bytes"] if isinstance(raw_a, dict) else raw_a
                x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x[:, 0]
                if int(sr) != 16000:
                    raise ValueError(f"expected 16 kHz audio for {split}:{gi}, got {sr}")
                out[gi] = {"text": str(t), "audio": np.ascontiguousarray(x, dtype=np.float32)}
        g += len(texts)
        if g > max(wanted):
            break
    missing = wanted - set(out)
    if missing:
        raise KeyError(f"missing {split} rows {sorted(missing)[:10]}")
    return out


def _raw_logmel(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(se.raw_logmel_offline(np.asarray(x, dtype=np.float32)), dtype=np.float32)


def _load_meta(path: Path) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cache_load_build(name: str, keys: list, builder, cache_dir: Optional[Path] = None) -> list[dict]:
    """Load/build raw-mel cache wave15/rawmels_<name>.npz; builder(missing_keys)->list[item]."""
    cdir = Path(cache_dir or WAVE15)
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"rawmels_{name}.npz"
    meta_path = cdir / f"rawmels_{name}_meta.json"
    cached: dict = {}
    if npz_path.exists() and meta_path.exists():
        try:
            meta = _load_meta(meta_path)
            with np.load(npz_path, allow_pickle=False) as z:
                for i, m in enumerate(meta):
                    k = f"mel_{i}"
                    if k in z:
                        cached[str(m["key"])] = {**m, "raw_mel": np.asarray(z[k], dtype=np.float32), "is_normalized": False}
        except Exception:  # noqa: BLE001
            cached = {}
    missing = [k for k in keys if k not in cached]
    if missing:
        built = builder(missing)
        for it in built:
            cached[str(it["key"])] = {**it, "is_normalized": False}
        keys_all = [k for k in keys if k in cached] + [k for k in cached if k not in keys]
        meta_out, arrs = [], {}
        for i, k in enumerate(keys_all):
            it = cached[k]
            meta_out.append({kk: it.get(kk) for kk in ("key", "ref", "dur_s", "set", "idx", "group") if it.get(kk) is not None})
            arrs[f"mel_{i}"] = np.ascontiguousarray(it["raw_mel"], dtype=np.float32)
        np.savez(npz_path, **arrs)
        meta_path.write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")
    missing_after = [k for k in keys if k not in cached]
    if missing_after:
        raise KeyError(f"raw mel cache missing keys: {missing_after[:5]}")
    return [{**cached[k]} for k in keys]


def _libri_meta_items(path: Path, key_field: str = "key") -> list:
    meta = _load_meta(path)
    items = []
    for i, m in enumerate(meta):
        if key_field == "key":
            key = str(m.get("key") or f"{m['set']}:{m['idx']}")
        else:
            key = f"{m['set']}:{int(m['idx'])}"
        items.append({"key": key, "set": str(m["set"]), "idx": int(m["idx"]), "ref": str(m.get("ref", "")),
                      "dur_s": float(m.get("dur_s") or 0.0), "group": str(m.get("group", ""))})
    return items


def _builder_libri_from_meta(meta_items: list, wanted_keys: list) -> list:
    by_key = {m["key"]: m for m in meta_items}
    wanted = [by_key[k] for k in wanted_keys]
    rows_by_split = {}
    for split in sorted({m["set"] for m in wanted}):
        idxs = [m["idx"] for m in wanted if m["set"] == split]
        rows_by_split[split] = _parquet_rows(split, idxs)
    out = []
    for m in wanted:
        row = rows_by_split[m["set"]][m["idx"]]
        raw = _raw_logmel(row["audio"])
        out.append({"key": m["key"], "set": m["set"], "idx": m["idx"],
                    "ref": m["ref"] or row["text"], "dur_s": round(len(row["audio"]) / 16000.0, 3),
                    "group": m.get("group", ""), "raw_mel": raw})
    return out


def load_dataset_items(repo: Path, tmp: Path, name: str, *, keys: Optional[Sequence[str]] = None,
                       limit: Optional[int] = None, cache_dir: Optional[Path] = None) -> list[dict]:
    """Return items ``{key, ref, dur_s, raw_mel|mel, is_normalized, ...}`` for a named dataset."""
    nm = str(name).strip().lower().replace("-", "")
    cache_dir = Path(cache_dir) if cache_dir is not None else (Path(tmp) / "wave15")
    wf = Path(tmp) / "wave9_wavefront"
    if nm == "libri90":
        meta = _libri_meta_items(wf / "meta_libri90.json", key_field="set_idx")
        all_keys = [m["key"] for m in meta]
        want = list(keys) if keys else all_keys
        bad = [k for k in want if k not in set(all_keys)]
        if bad:
            raise KeyError(f"unknown libri90 keys: {bad[:5]}")
        items = _cache_load_build("libri90", want, lambda mk: _builder_libri_from_meta(meta, mk), cache_dir)
    elif nm in ("long27", "long47"):
        src = wf / "meta_long27.json" if nm == "long27" else (Path(tmp) / "wave11_collapse" / "meta_long47.json")
        meta = _libri_meta_items(src, key_field="key")
        all_keys = [m["key"] for m in meta]
        want = list(keys) if keys else all_keys
        bad = [k for k in want if k not in set(all_keys)]
        if bad:
            raise KeyError(f"unknown {nm} keys: {bad[:5]}")
        items = _cache_load_build(nm, want, lambda mk: _builder_libri_from_meta(meta, mk), cache_dir)
    elif nm == "canaries":
        want = list(keys) if keys else list(CANARY_12)
        long_meta = {m["key"]: m for m in _libri_meta_items(wf / "meta_long27.json", key_field="key")}
        libri_meta = {m["key"]: m for m in _libri_meta_items(wf / "meta_libri90.json", key_field="set_idx")}

        def _resolve(k: str) -> dict:
            if k in long_meta:
                return {**long_meta[k], "key": k}
            if k in libri_meta:
                return {**libri_meta[k], "key": k}
            # plan canary naming: known:1790 is stored as test-clean_long:1790 in long-27 meta
            if k.startswith("known:") and k.split(":", 1)[1].isdigit():
                idx = int(k.split(":", 1)[1])
                for m in long_meta.values():
                    if int(m["idx"]) == idx:
                        return {**m, "key": k}
                for m in libri_meta.values():
                    if int(m["idx"]) == idx:
                        return {**m, "key": k}
            if ":" in k:
                sp, idx = k.rsplit(":", 1)
                if sp in ("test-clean", "test-other") and idx.isdigit():
                    return {"key": k, "set": sp, "idx": int(idx), "ref": "", "dur_s": 0.0, "group": "canary"}
            raise KeyError(f"cannot resolve canary key {k!r}")

        def build(mk):
            resolved = [_resolve(k) for k in mk]
            by_key = {m["key"]: m for m in resolved}
            rows = {}
            for split in sorted({m["set"] for m in resolved}):
                rows[split] = _parquet_rows(split, [m["idx"] for m in resolved if m["set"] == split])
            out = []
            for k in mk:
                m = by_key[k]
                row = rows[m["set"]][m["idx"]]
                out.append({"key": k, "set": m["set"], "idx": m["idx"], "ref": m["ref"] or row["text"],
                            "dur_s": round(len(row["audio"]) / 16000.0, 3), "group": m.get("group", ""),
                            "raw_mel": _raw_logmel(row["audio"])})
            return out

        _resolve_all = [_resolve(k) for k in want]
        items = _cache_load_build("canaries", want, build, cache_dir)
    elif nm == "tv":
        want = list(keys) if keys else ["tv"]

        def build(mk):
            import soundfile as sf
            wav = Path(repo) / "testing_video_english_16k.wav"
            ref_doc = json.loads((Path(repo) / "results" / "parakeet06b_v2_local.json").read_text(encoding="utf-8"))
            ref = str(ref_doc.get("testing_video_text", ""))
            x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x[:, 0]
            if int(sr) != 16000:
                raise ValueError(f"TV wav sample rate {sr} != 16000")
            x = np.ascontiguousarray(x, dtype=np.float32)
            return [{"key": "tv", "ref": ref, "dur_s": round(len(x) / 16000.0, 3), "set": "tv", "idx": 0,
                     "group": "tv", "raw_mel": _raw_logmel(x)}]

        items = _cache_load_build("tv", want, build, cache_dir)
    elif nm == "monsoon6":
        base = Path(tmp) / "monsoon"
        if not (base / "refs.json").exists():
            raise FileNotFoundError(
                f"Monsoon6 audio/refs not found at {base} (Temp/opencode/monsoon was absent on 2026-12-23); "
                "copy the 6 wavs + refs.json or pass cached raw mels under wave15/rawmels_monsoon6.npz")
        import soundfile as sf
        refs = {str(r["id"]): str(r["text"]) for r in json.loads((base / "refs.json").read_text(encoding="utf-8-sig"))}
        wavs = sorted(base.glob("*.wav"))[:6]
        if len(wavs) < 6:
            raise FileNotFoundError(f"expected 6 monsoon wavs in {base}, found {len(wavs)}")

        def build(mk):
            out = []
            for i, w in enumerate(wavs):
                x, sr = sf.read(str(w), dtype="float32", always_2d=False)
                if x.ndim > 1:
                    x = x[:, 0]
                if int(sr) != 16000:
                    raise ValueError(f"monsoon wav {w.name} sr={sr} != 16000")
                x = np.ascontiguousarray(x, dtype=np.float32)
                out.append({"key": str(w.stem), "ref": refs.get(w.stem, ""), "dur_s": round(len(x) / 16000.0, 3),
                            "set": "monsoon6", "idx": i, "group": "monsoon6", "raw_mel": _raw_logmel(x)})
            return out

        want = list(keys) if keys else [w.stem for w in wavs]
        items = _cache_load_build("monsoon6", want, build, cache_dir)
    elif nm == "sample282":
        z = np.load(Path(tmp) / "wave12" / "sample282_runmels.npz", allow_pickle=False)
        meta = _load_meta(Path(tmp) / "wave12" / "sample282_runmels_meta.json")
        by_key = {str(m["key"]): (i, m) for i, m in enumerate(meta)}
        want = list(keys) if keys else [str(m["key"]) for m in meta]
        items = []
        for k in want:
            if k not in by_key:
                raise KeyError(f"unknown sample282 key {k!r}")
            i, m = by_key[k]
            items.append({"key": k, "ref": str(m.get("ref", "")), "dur_s": float(m.get("dur_s") or 0.0),
                          "set": m.get("set"), "idx": m.get("idx"), "group": m.get("group", "sample282"),
                          "mel": np.asarray(z[f"mel_{i}"], dtype=np.float32), "is_normalized": True})
    else:
        raise ValueError(f"unknown dataset {name!r}; choose libri90|long27|tv|monsoon6|canaries|sample282")
    if limit:
        items = items[: int(limit)]
    return items


# ---------------------------------------------------------------------------
# Lookahead capturing encoder (no tracked-file edits)
# ---------------------------------------------------------------------------
class LookaheadEncoder(se.StatefulParakeetEncoder):
    """StatefulParakeetEncoder capturing full E-row outputs from IOBinding runs.

    ``_io_run`` copies ``out[0]`` ([1024, E]) before the preallocated IOBinding buffer is reused;
    ``feed_mel`` / ``finish`` then attach ``lookahead_frames = full[core:E]`` ([E-core, 1024]) and
    ``full_frames`` to each returned ChunkResult.  Chunks with E < core_q use the plain session.run
    tail path and have core == E (no lookahead rows).  Requires IOBinding for full-window chunks.
    """

    def __init__(self, *args, **kwargs):
        self._la_queue: list = []
        super().__init__(*args, **kwargs)

    def _io_run(self, feeds: dict, E: int, T_total: int) -> dict:
        d = super()._io_run(feeds, E, T_total)
        out = d["outputs"]
        self._la_queue.append({"E": int(E), "T_total": int(T_total),
                               "outputs": np.array(out[0], dtype=np.float32, copy=True, order="C")})
        return d

    def _attach(self, chunks: list) -> list:
        out = []
        for ch in chunks:
            if int(ch.T_new) >= int(self.core_q):
                if not self._la_queue:
                    raise RuntimeError("LookaheadEncoder: missing captured output for chunk with T_new >= core_q "
                                       "(IOBinding must be active for full-window chunks)")
                cap = self._la_queue.pop(0)
                if cap["E"] != int(ch.T_new) or cap["T_total"] != int(ch.T_total):
                    raise RuntimeError(f"LookaheadEncoder capture mismatch: {cap['E']}/{cap['T_total']} vs "
                                       f"{ch.T_new}/{ch.T_total}")
                full = np.ascontiguousarray(cap["outputs"].T)  # [E, 1024]
                ch.full_frames = full
                ch.lookahead_frames = np.ascontiguousarray(full[int(ch.core):int(ch.T_new)], dtype=np.float32)
            else:
                ch.full_frames = np.ascontiguousarray(ch.frames, dtype=np.float32)
                ch.lookahead_frames = np.zeros((0, se.ENC_DIM), dtype=np.float32)
            out.append(ch)
        if self._la_queue:
            raise RuntimeError(f"LookaheadEncoder: {len(self._la_queue)} unconsumed captured outputs")
        return out

    def feed_mel(self, mel_new: np.ndarray):
        self._la_queue.clear()
        try:
            chunks = super().feed_mel(mel_new)
        except Exception:
            self._la_queue.clear()
            raise
        return self._attach(chunks)

    def finish(self, *, max_chunks: Optional[int] = None):
        self._la_queue.clear()
        try:
            chunks = super().finish(max_chunks=max_chunks)
        except Exception:
            self._la_queue.clear()
            raise
        return self._attach(chunks)


# ---------------------------------------------------------------------------
# speculative decode pass
# ---------------------------------------------------------------------------
def _spec_tokens_from_chunk(tdt: se.IncrementalTDT, ch, *, measure: bool = True) -> tuple:
    """Snapshot TDT, feed lookahead rows (la), annotate tokens with local_j/horizon, restore."""
    la = getattr(ch, "lookahead_frames", None)
    z = tdt.snapshot_state()
    t0 = time.perf_counter()
    recs = tdt.feed(la) if (la is not None and len(la)) else []
    dt_ms = (time.perf_counter() - t0) * 1000.0 if measure else 0.0
    tdt.restore_state(z)
    toks = []
    for r in recs:
        frame = int(r["frame"])
        j = frame - int(ch.emitted_before)
        h = int(ch.T_new) - 1 - j
        toks.append({"frame": frame, "local_j": j, "horizon": h, "token": int(r["token"]), "piece": str(r["piece"])})
    return toks, float(dt_ms)


def tile_transcript_at_horizon(chunk_records: list[dict], h: int) -> str:
    """Frame-ownership tiling for WER(h) (see module docstring).

    chunk_records: list of dicts with ``emitted_before``, ``core``, ``T_new``, ``core_tokens``
    (``[{frame,piece,token}]``), ``lookahead_tokens`` (``[{frame,local_j,horizon,piece,token}]``).
    For each core region [s, s+core): take tokens from earlier chunks' speculative streams (in
    chronological order, earliest first) whose tokens have local_j <= T_new_d - 1 - h (horizon>=h)
    and whose global frame lies in the region; anything uncovered falls back to the core tokens.
    """
    pieces: list[str] = []
    for ci, ch in enumerate(chunk_records):
        reg_s = int(ch["emitted_before"])
        reg_e = reg_s + int(ch["core"])
        uncovered = [(reg_s, reg_e)] if reg_e > reg_s else []
        # earlier chunks' probe streams (chronological = frame order); intersect with core region
        for d in range(max(0, ci - 4), ci):
            if not uncovered:
                break
            pd = chunk_records[d]
            p_s = int(pd["emitted_before"]) + int(pd["core"])
            p_e = int(pd["emitted_before"]) + int(pd["T_new"]) - int(h)  # frames with horizon >= h
            if p_e <= p_s:
                continue
            for seg_s, seg_e in list(uncovered):
                lo, hi = max(seg_s, p_s), min(seg_e, p_e)
                if hi <= lo:
                    continue
                toks = [t for t in pd["lookahead_tokens"] if int(t["horizon"]) >= int(h) and lo <= int(t["frame"]) < hi]
                pieces.extend(t["piece"] for t in toks)
                # remove [lo, hi) from uncovered
                new_unc = []
                for a, b in uncovered:
                    if b <= lo or a >= hi:
                        new_unc.append((a, b))
                    else:
                        if a < lo:
                            new_unc.append((a, lo))
                        if b > hi:
                            new_unc.append((hi, b))
                uncovered = new_unc
        for seg_s, seg_e in uncovered:
            toks = [t for t in ch["core_tokens"] if seg_s <= int(t["frame"]) < seg_e]
            pieces.extend(t["piece"] for t in toks)
    return se.TDTDecoder.pieces_to_text(pieces)


def run_pass_1a(session, tdt_decoder: se.TDTDecoder, mel_norm: np.ndarray, *, key: str = "", ref: str = "",
                horizons: Sequence[int] = HORIZONS_1A, with_offline: bool = False, wn=None) -> dict:
    """Single U24 pass with lookahead-row speculative decode over normalized mel [128, T_mel]."""
    mel = np.ascontiguousarray(np.asarray(mel_norm, dtype=np.float32))
    enc = LookaheadEncoder(session, core_q=16, lookahead=24, left_cache=128, cache_window=128,
                           mask_mode="chunk_full", hide_lookahead_keys=False, use_iobinding=True, conv_halo="none")
    enc.conv_halo = "none"
    enc.set_chunk_halo_policy(None)
    tdt = se.IncrementalTDT(tdt_decoder)
    tdt.reset()
    wall0 = time.perf_counter()
    chunks = list(enc.feed_mel(mel)) + list(enc.finish())
    chunk_records = []
    spec_ms: list[float] = []
    committed_ids: list[int] = []
    committed_pieces: list[str] = []
    for ci, ch in enumerate(chunks):
        core_recs = tdt.feed(ch.frames)
        core_toks = [{"frame": int(r["frame"]), "token": int(r["token"]), "piece": str(r["piece"])} for r in core_recs]
        committed_ids.extend(t["token"] for t in core_toks)
        committed_pieces.extend(t["piece"] for t in core_toks)
        la = getattr(ch, "lookahead_frames", np.zeros((0, se.ENC_DIM), dtype=np.float32))
        if len(la):
            spec_toks, dt_ms = _spec_tokens_from_chunk(tdt, ch)
            spec_ms.append(dt_ms)
        else:
            spec_toks, dt_ms = [], 0.0
        chunk_records.append({
            "chunk": ci, "emitted_before": int(ch.emitted_before), "emitted_after": int(ch.emitted_after),
            "core": int(ch.core), "T_new": int(ch.T_new), "T_total": int(ch.T_total),
            "enc_s": round(float(ch.enc_s), 6), "spec_dec_ms": round(float(dt_ms), 4),
            "n_core_tokens": len(core_toks), "core_tokens": core_toks,
            "lookahead_tokens": spec_toks,
        })
    wall_s = time.perf_counter() - wall0
    horizons = [int(h) for h in horizons]
    texts = {str(h): tile_transcript_at_horizon(chunk_records, h) for h in horizons}
    committed_text = se.TDTDecoder.pieces_to_text(committed_pieces)
    texts["committed"] = committed_text
    # token survival vs committed / next chunk / offline
    all_spec = [(t["token"], t["horizon"], ci) for ci, rec in enumerate(chunk_records) for t in rec["lookahead_tokens"]]
    surv_committed, surv_next = {}, {}
    for h in horizons:
        seq = [tok for tok, hz, _ci in all_spec if hz >= h]
        surv_committed[str(h)] = {"matched": lcs_length(seq, committed_ids) if seq else 0, "n": len(seq)}
        matched_n = tot_n = 0
        for ci in range(len(chunk_records) - 1):
            nxt = chunk_records[ci + 1]
            seg_s, seg_e = int(nxt["emitted_before"]), int(nxt["emitted_before"]) + int(nxt["core"])
            sp = [int(t["token"]) for t in chunk_records[ci]["lookahead_tokens"]
                  if int(t["horizon"]) >= h and seg_s <= int(t["frame"]) < seg_e]
            if sp:
                cf = [int(t["token"]) for t in nxt["core_tokens"] if seg_s <= int(t["frame"]) < seg_e]
                matched_n += lcs_length(sp, cf)
                tot_n += len(sp)
        surv_next[str(h)] = {"matched": int(matched_n), "n": int(tot_n)}
    offline_text = None
    surv_offline = {}
    if with_offline:
        frames_all = se.single_shot_encode(session, mel)
        offline_text, _joins, trace = se.batch_tdt(tdt_decoder, frames_all, return_trace=True)
        off_ids = [int(r["token"]) for r in trace]
        for h in horizons:
            seq = [tok for tok, hz, _ci in all_spec if hz >= h]
            surv_offline[str(h)] = {"matched": lcs_length(seq, off_ids) if seq else 0, "n": len(seq)}
    # per-h WER vs ref
    benchmark = {}
    for h in horizons:
        benchmark[str(h)] = wer_counts(ref, texts[str(h)], wn)
    row = {
        "key": key, "ref": ref, "dur_s": round(float(mel.shape[1]) / 100.0, 3), "T_mel": int(mel.shape[1]),
        "horizons": horizons, "texts_by_h": texts,
        "wer_by_h": {str(h): benchmark[str(h)] for h in horizons},
        "wer_committed": wer_counts(ref, committed_text, wn),
        "token_survival_vs_committed_by_h": {
            k: {"matched": v["matched"], "n": v["n"],
                "survival": (round(v["matched"] / v["n"], 6) if v["n"] else None)}
            for k, v in surv_committed.items()},
        "token_survival_vs_next_chunk_by_h": {
            k: {"matched": v["matched"], "n": v["n"],
                "survival": (round(v["matched"] / v["n"], 6) if v["n"] else None)}
            for k, v in surv_next.items()},
        "token_survival_vs_offline_by_h": (
            {k: {"matched": v["matched"], "n": v["n"],
                 "survival": (round(v["matched"] / v["n"], 6) if v["n"] else None)}
             for k, v in surv_offline.items()} if with_offline else None),
        "offline_text": offline_text,
        "n_chunks": len(chunk_records),
        "n_spec_tokens": len(all_spec),
        "spec_dec_ms_stats": _stats_ms(spec_ms),
        "spec_dec_ms_total": round(float(sum(spec_ms)), 3),
        "committed_ids": committed_ids, "committed_text": committed_text,
        "chunks": chunk_records, "wall_s": round(wall_s, 3),
    }
    return row


def _stats_ms(vals: Sequence[float]) -> dict:
    xs = [float(v) for v in vals if v is not None]
    if not xs:
        return {"mean": None, "p50": None, "p95": None, "max": None, "n": 0}
    s = sorted(xs)
    p = lambda q: s[min(len(s) - 1, int(round(q * (len(s) - 1))))]
    return {"mean": round(float(np.mean(s)), 3), "p50": round(p(0.5), 3), "p95": round(p(0.95), 3),
            "max": round(max(s), 3), "n": len(s)}


# ---------------------------------------------------------------------------
# checkpoint / JSON schema / CLI
# ---------------------------------------------------------------------------
def _git_info() -> dict:
    out = {"git_sha": None, "git_dirty": None}
    try:
        import subprocess
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        out["git_sha"] = r.stdout.strip() if r.returncode == 0 else None
        r = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        out["git_dirty"] = bool(r.stdout.strip()) if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        pass
    return out


class Checkpoint:
    def __init__(self, ckpt_dir: Path, signature: dict):
        self.dir = Path(ckpt_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sig_path = self.dir / "run_signature.json"
        self.rows_path = self.dir / "rows.jsonl"
        if self.sig_path.exists():
            old = json.loads(self.sig_path.read_text(encoding="utf-8"))
            if old != signature:
                raise RuntimeError(f"checkpoint dir {self.dir} belongs to a different run signature; use fresh --ckpt-dir")
        else:
            if self.rows_path.exists() and self.rows_path.stat().st_size > 0:
                raise RuntimeError(f"{self.rows_path} exists without run_signature.json; use fresh --ckpt-dir")
            self.sig_path.write_text(json.dumps(signature, indent=1, sort_keys=True), encoding="utf-8")

    def load_rows(self) -> dict:
        rows = {}
        if self.rows_path.exists():
            for line in self.rows_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if "key" in r:
                    rows[str(r["key"])] = r
        return rows

    def append(self, row: dict) -> None:
        with self.rows_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _row_slim(row: dict) -> dict:
    out = {k: v for k, v in row.items() if k not in ("chunks", "committed_ids")}
    out["chunks"] = [{k: v for k, v in c.items()} for c in row.get("chunks", [])]
    return out


def _schema_1a(args, rows: list[dict], runtime: dict, *, lock_wait_s: float = 0.0, notes: str = "") -> dict:
    gi = _git_info()
    rows = sorted(rows, key=lambda r: r.get("key", ""))
    horizons = [int(h) for h in (rows[0].get("horizons") if rows else HORIZONS_1A)]
    audio_s = float(sum(float(r.get("dur_s") or 0.0) for r in rows))
    def corpus(wer_field: str):
        ed = sum(int((r.get(wer_field) or {}).get("edits", 0)) for r in rows)
        wd = sum(int((r.get(wer_field) or {}).get("words", 0)) for r in rows)
        pe = sum(int((r.get(wer_field) or {}).get("penalty", 0)) for r in rows)
        return (round(100.0 * (ed + pe) / wd, 4) if wd else None)
    wer_by_h = {}
    for h in horizons:
        ed = sum(int(((r.get("wer_by_h") or {}).get(str(h)) or {}).get("edits", 0)) for r in rows)
        wd = sum(int(((r.get("wer_by_h") or {}).get(str(h)) or {}).get("words", 0)) for r in rows)
        pe = sum(int(((r.get("wer_by_h") or {}).get(str(h)) or {}).get("penalty", 0)) for r in rows)
        wer_by_h[str(h)] = round(100.0 * (ed + pe) / wd, 4) if wd else None
    surv_by_h = {}
    for h in horizons:
        m = sum(int(((r.get("token_survival_vs_committed_by_h") or {}).get(str(h)) or {}).get("matched", 0)) for r in rows)
        n = sum(int(((r.get("token_survival_vs_committed_by_h") or {}).get(str(h)) or {}).get("n", 0)) for r in rows)
        surv_by_h[str(h)] = round(m / n, 6) if n else None
    spec_ms = [float(r.get("spec_dec_ms_stats", {}).get("mean") or 0.0) for r in rows if r.get("spec_dec_ms_stats", {}).get("n")]
    # pooled extra decode ms/chunk from per-row sums/counts
    sm_tot = sum(float(r.get("spec_dec_ms_total") or 0.0) for r in rows)
    n_chunks = sum(int(r.get("n_chunks") or 0) for r in rows)
    enc_s = sum(float(c.get("enc_s") or 0.0) for r in rows for c in (r.get("chunks") or []))
    wall_s = sum(float(r.get("wall_s") or 0.0) for r in rows)
    result = {
        "experiment_id": "exp1a_lookahead_u24",
        "track": "A",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_sha": gi["git_sha"], "git_dirty": gi["git_dirty"],
        "runtime": {"ort_version": runtime.get("ort_version"), "ep": "CPUExecutionProvider",
                    "threads": int(args.threads), "cpu": runtime.get("cpu"), "contention_flag": bool(lock_wait_s > 1.0)},
        "config": {"q_tick": None, "q_commit": 16, "a_commit": 24, "a_min": None, "L": 128, "W": 128,
                   "normalizer": "running", "boundary_fix": "none", "rescue": "off", "final_pass": "off",
                   "horizons": horizons, "with_offline": bool(args.with_offline)},
        "dataset": {"name": str(args.datasets), "n_utts": len(rows), "audio_s": round(audio_s, 2), "scorer": "whisper_proxy"},
        "accuracy": {
            "offline_anchor_wer": None,
            "spine_pure_wer": corpus("wer_committed"),
            "spine_effective_wer": None,
            "mutable_wer_by_h": {str(h): wer_by_h[str(h)] for h in (0, 2, 4, 6, 8, 12, 16, 20) if str(h) in wer_by_h},
            "token_survival_by_h": {str(h): surv_by_h[str(h)] for h in (0, 2, 4, 6, 8, 12, 16, 20) if str(h) in surv_by_h},
            "token_survival_vs_next_chunk_by_h": {
                str(h): (lambda mm_nn: round(mm_nn[0] / mm_nn[1], 6) if mm_nn[1] else None)(
                    (sum(int(((r.get("token_survival_vs_next_chunk_by_h") or {}).get(str(h)) or {}).get("matched", 0)) for r in rows),
                     sum(int(((r.get("token_survival_vs_next_chunk_by_h") or {}).get(str(h)) or {}).get("n", 0)) for r in rows)))
                for h in horizons},
            "flicker_edits_per_100w": None,
            "fallback_count": 0, "rescue_count": 0,
            "empty_count": sum(1 for r in rows if not (r.get("committed_text") or "").strip()),
            "loop_4gram_count": 0,
            "commit_exact_vs_u24": None,
        },
        "latency_s": {"tick_s": None, "ttft_p50": None, "mutable_lag_p50": None, "mutable_lag_p95": None,
                      "spine_lag_p50": None, "spine_lag_p95": None, "eos_finalize_p50": None},
        "compute": {
            "e2e_rtf": round(wall_s / audio_s, 5) if audio_s > 0 else None,
            "enc_rtf": round(enc_s / audio_s, 5) if audio_s > 0 else None,
            "probe_rtf": None, "dec_rtf": None, "verify_rtf": None,
            "chunk_ms_mean": round(1000.0 * enc_s / n_chunks, 3) if n_chunks else None,
            "chunk_ms_p50": None, "chunk_ms_p95": None, "chunk_ms_max": None,
            "extra_spec_dec_ms_per_chunk": round(sm_tot / n_chunks, 4) if n_chunks else None,
            "peak_rss_mb": None, "steady_rss_mb": None, "cold_start_s": runtime.get("cold_start_s"),
        },
        "gate_verdict": "DIAGNOSTIC",
        "notes": notes,
        "diagnostics": {
            "wer_by_h_percent": wer_by_h,
            "token_survival_vs_committed_by_h": surv_by_h,
            "tile_definition": ("WER(h): frame-ownership tiled transcript; earliest earlier-chunk speculative tokens with "
                                "horizon>=h (local_j <= T_new_d-1-h) cover the core segment, covered frames otherwise use "
                                "committed core tokens; h=23 is nearly committed, h=8 = previous chunk rows 16..31, "
                                "h<8 includes two-chunks-early rows 32..39-h."),
            "lock_wait_s": round(float(lock_wait_s), 3),
            "spec_dec_ms_per_chunk_stats": _stats_ms([float(r.get("spec_dec_ms_stats", {}).get("mean") or 0.0)
                                                      for r in rows for _ in range(int(r.get("n_chunks") or 0))]),
        },
    }
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Exp 1A lookahead-row speculative decode + WER(h) curve")
    ap.add_argument("--datasets", default="libri90",
                    help="comma list: libri90,long27,tv,monsoon6,canaries,sample282")
    ap.add_argument("--keys", default="", help="comma list of keys (applied to every dataset; optional)")
    ap.add_argument("--limit", type=int, default=0, help="limit utterances per dataset (0=all)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--with-offline", action="store_true",
                    help="also run whole-file single_shot_encode + batch_tdt for offline token survival")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default=None,
                    help="patched-graph cache dir (default wave12/rewind_onnx_cache, conv_halo graph)")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--lock-max-wait", type=float, default=None,
                    help="seconds to wait for heavy_eval.lock before giving up (default: wait indefinitely)")
    ap.add_argument("--check-env", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    datasets = [d.strip() for d in str(args.datasets).split(",") if d.strip()]
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] or None
    if args.check_env:
        payload = {"datasets": datasets, "horizons": list(HORIZONS_1A), "whisper_normalizer": get_whisper_normalizer() is not None,
                   "raw_mel_cache_dir": str(WAVE15), "heavy_lock": str(HEAVY_LOCK),
                   "heavy_lock_busy": Path(HEAVY_LOCK).exists(),
                   "sample282_mels": (TMP / "wave12" / "sample282_runmels.npz").exists(),
                   "libri90_meta": (TMP / "wave9_wavefront" / "meta_libri90.json").exists(),
                   "long27_meta": (TMP / "wave9_wavefront" / "meta_long27.json").exists(),
                   "tv_wav": (ROOT / "testing_video_english_16k.wav").exists(),
                   "monsoon6_dir": (TMP / "monsoon").exists()}
        print(json.dumps(payload, indent=1))
        return 0
    try:
        work = []
        for ds in datasets:
            items = load_dataset_items(ROOT, TMP, ds, keys=(keys if ds != "libri90" or keys else None),
                                       limit=(args.limit or None))
            for it in items:
                work.append((ds, it))
    except Exception as e:  # noqa: BLE001
        print(f"[exp1a] dataset error: {e}", file=sys.stderr)
        return 1
    if not work:
        print("[exp1a] no items", file=sys.stderr)
        return 1
    print(f"[exp1a] n={len(work)} datasets={datasets} audio_s={sum(float(it.get('dur_s') or 0) for _ds, it in work):.1f}", flush=True)
    if args.dry_run:
        for ds, it in work:
            m = it.get("raw_mel") if it.get("raw_mel") is not None else it.get("mel")
            print(f"  {ds:8s} key={it['key']} dur_s={it.get('dur_s')} mel={None if m is None else m.shape} "
                  f"normalized={bool(it.get('is_normalized'))} ref_words={len((it.get('ref') or '').split())}")
        return 0

    wn = get_whisper_normalizer()
    runtime = {"threads": int(args.threads), "cpu": None, "ort_version": None, "cold_start_s": None}
    try:
        import platform, onnxruntime as ort
        runtime["cpu"] = platform.processor() or platform.machine()
        runtime["ort_version"] = str(ort.__version__)
    except Exception:  # noqa: BLE001
        pass
    ckpt = None
    done: dict = {}
    if args.ckpt_dir:
        sig = {"experiment_id": "exp1a_lookahead_u24", "datasets": datasets,
               "keys": [it["key"] for _ds, it in work], "threads": int(args.threads),
               "with_offline": bool(args.with_offline), "horizons": list(HORIZONS_1A)}
        ckpt = Checkpoint(Path(args.ckpt_dir), sig)
        done = ckpt.load_rows()
        if done:
            print(f"[exp1a] resuming: {len(done)} rows already checkpointed", flush=True)

    lock_wait_s = 0.0
    rows_run = []
    try:
        with HeavyLock(verbose=True, max_wait_s=args.lock_max_wait) as lock:
            lock_wait_s = lock.wait_s
            t0 = time.perf_counter()
            enc_path = se.resolve_model_paths(args.model_dir).encoder if args.model_dir else None
            cache_dir = Path(args.cache_dir) if args.cache_dir else (TMP / "wave12" / "rewind_onnx_cache")
            graph_opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
            session = se.build_encoder_session(enc_path, lookahead_q=16, threads=int(args.threads),
                                               cache_dir=cache_dir, verbose=True, check=True, graph_opts=graph_opts)
            tdt_decoder = se.TDTDecoder(args.model_dir, threads=int(args.threads))
            runtime["cold_start_s"] = round(time.perf_counter() - t0, 2)
            runtime["graph_cache_dir"] = str(cache_dir) if cache_dir.exists() else "built-in-memory"
            for idx, (ds, it) in enumerate(work):
                key = str(it["key"])
                if key in done:
                    continue
                if it.get("is_normalized"):
                    norm_mel = np.ascontiguousarray(it["mel"], dtype=np.float32)
                else:
                    norm = se.RunningNormalizer()
                    norm.set_encoder_geometry(16, 24)
                    raw = np.asarray(it["raw_mel"], dtype=np.float32)
                    nm = np.asarray(norm.update(raw), dtype=np.float32)
                    tail = np.asarray(norm.flush(), dtype=np.float32)
                    norm_mel = nm if tail.shape[1] == 0 else np.ascontiguousarray(np.concatenate([nm, tail], axis=1), dtype=np.float32)
                row = run_pass_1a(session, tdt_decoder, norm_mel, key=key, ref=str(it.get("ref") or ""),
                                  horizons=HORIZONS_1A, with_offline=bool(args.with_offline), wn=wn)
                row["dur_s"] = float(it.get("dur_s") or row["dur_s"])
                row["dataset"] = ds
                if args.ckpt_dir:
                    ckpt.append(_row_slim(row))
                done[key] = _row_slim(row)
                rows_run.append(done[key])
                wer6 = (row["wer_by_h"].get("6") or {}).get("wer")
                wer8 = (row["wer_by_h"].get("8") or {}).get("wer")
                sm = row["spec_dec_ms_stats"]
                print(f"[exp1a] {idx + 1}/{len(work)} {key}: chunks={row['n_chunks']} spec_tok={row['n_spec_tokens']} "
                      f"wer(h=6)={wer6} wer(h=8)={wer8} committed_wer={row['wer_committed']['wer']} "
                      f"spec_ms/chunk={sm['mean']}ms total={sm['n']}", flush=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    all_rows = list(done.values())
    result = _schema_1a(args, all_rows, runtime, lock_wait_s=lock_wait_s,
                        notes=f"run_rows={len(rows_run)} resumed_rows={len(all_rows) - len(rows_run)}; WER in percent (whisper_proxy)")
    if args.ckpt_dir:
        result["ckpt_dir"] = str(args.ckpt_dir)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[exp1a] wrote {args.out_json}", flush=True)
    else:
        print(json.dumps({"accuracy": result["accuracy"], "compute": result["compute"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
