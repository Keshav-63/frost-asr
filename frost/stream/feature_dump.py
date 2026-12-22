"""Optional, default-off per-chunk feature dump sidecar for FROST streaming runs.

Task 0.4 / Exp 3D (`docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md`): piggyback a
lightweight per-chunk feature JSONL dump onto `experiments/full_libri_bench.py`
and `experiments/earnings22_aa_bench.py` without touching default decode
behavior.

Design
------
* **Pure read-only callback.**  :class:`FeatureDumper` attaches via the existing
  ``StatefulParakeetSession.on_chunk`` hook (and chains any previous callback).
  It reads the already-populated :class:`ChunkResult` (``chunk``, ``tokens``,
  ``raw_mel_max``, ``frames``, ``joiner``, ``join_stats``) and never mutates
  session/chunk state.
* **Optional real joiner stats.**  When ``collect_join_stats=True`` is set on
  :class:`IncrementalTDT` (done by :meth:`FeatureDumper.attach` when
  ``stats_enabled=True``), ``IncrementalTDT.feed`` derives ``p_blank_mean`` and
  ``token_logprob_mean`` from the joiner logits it already computed for greedy
  decoding (no extra ORT call, no change to argmax/state/token stream; proven
  bit-identical by ``tests/test_feature_dump.py``).  Without it both fields are
  written as ``null`` (never faked).
* **JSONL layout.**  ``PATH`` holds one compact JSON object per encoder chunk
  (no header/marker rows).  Sidecars live next to ``PATH``:
  ``PATH.meta.json`` (schema, run signature, field availability notes) and
  ``PATH.done.jsonl`` (per-utterance completion journal for resume-safe append).
* **Resume safety.**  Rows are buffered for the current utterance and appended
  at :meth:`FeatureDumper.end_utterance` (call it *before* writing the
  benchmark checkpoint row).  On reopen, completed utterances (validated
  against ``PATH.done.jsonl``) are never duplicated; truncated/garbage lines and
  partial utterances from an interrupted run are dropped by an atomic repair.
  A run signature mismatch raises instead of mixing runs.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

FEATURE_DUMP_VERSION = 1
FEATURE_DUMP_SCHEMA = "frost_feature_dump_v1"

REQUIRED_FIELDS = (
    "chunk_idx",
    "utt_id",
    "idx",
    "parent_id",
    "n_tok",
    "raw_mel_max_db",
    "final_frame_norm_mean",
    "joiner_p_blank_mean",
    "token_logprob_mean",
)

EXTRA_FIELDS = (
    "token_logprob_min",
    "core",
    "n_joins",
    "n_blank_joins",
    "frames_advanced",
    "core_end_s",
    "utt_key",
)

FIELD_AVAILABILITY = {
    "chunk_idx": "utterance-level 0-based encoder chunk index (ChunkResult.chunk)",
    "utt_id": "utterance id (full_libri: LibriSpeech utt id; earnings22: chunk id)",
    "idx": "full_libri: per-split utterance index; earnings22: chunk_index within the parent call",
    "parent_id": "earnings22 parent call id; null for full_libri",
    "n_tok": "number of streaming tokens emitted by this chunk (len(ChunkResult.tokens))",
    "raw_mel_max_db": (
        "max raw log-mel value (dB) over this chunk's core mel frames (ChunkResult.raw_mel_max); "
        "null when no raw mel history exists (feed_mel mode)"
    ),
    "final_frame_norm_mean": (
        "mean L2 norm over core encoder frames [core, 1024] (float64 accumulation); "
        "same definition as wave-13 h01_feature_dump.py 'norm'"
    ),
    "joiner_p_blank_mean": (
        "REAL when TDT join stats are enabled: mean over every joiner call in this chunk of softmax "
        "P(blank) over the 1025-way vocab head (duration logits excluded). null when join stats are off"
    ),
    "token_logprob_mean": (
        "REAL when TDT join stats are enabled: mean over emitted tokens of log softmax P(emitted token) "
        "under the 1025-way vocab head. null when no token was emitted in this chunk (blank-only chunk) "
        "or join stats are off"
    ),
    "token_logprob_min": "min emitted-token log softmax prob in this chunk; null alongside token_logprob_mean",
    "core": "core encoder frames emitted by this chunk (ChunkResult.core)",
    "n_joins": "joiner calls in this chunk (ChunkResult.joiner / join_stats)",
    "n_blank_joins": "joiner calls that predicted blank in this chunk",
    "frames_advanced": "TDT frames advanced within this chunk",
    "core_end_s": "audio-clock end time of this chunk's core frames (seconds, 4 decimals)",
    "utt_key": "resume/dedupe key: full_libri '<split>:<idx>'; earnings22 '<parent_id>:<chunk_index>'",
}

NOTES = (
    "All required fields are emitted on every row; unavailable metrics are null, never fabricated.",
    "joiner_p_blank_mean/token_logprob_mean/token_logprob_min come from optional IncrementalTDT "
    "collect_join_stats=True computed on logits already produced for greedy decode (no extra ORT calls, "
    "default decode bit-identical).",
    "Rescued (rewind) utterances: rows are keyed by chunk_idx and end_utterance() keeps only the final "
    "committed chunk timeline, so stale pre-rescue chunks are dropped and replayed chunks appear once.",
)


def _finite_float(x: Any) -> Optional[float]:
    """Return a finite Python float or None (never NaN/inf)."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _int_or_none(x: Any) -> Optional[int]:
    if x is None or isinstance(x, bool):
        return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _clean(obj: Any) -> Any:
    """Recursively convert numpy scalars to Python types and non-finite floats to None."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _finite_float(obj)
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return str(obj)


def frame_norm_mean(frames: Any) -> Optional[float]:
    """Mean L2 norm of core encoder frames ``[core, 1024]`` (None if empty/invalid)."""
    if frames is None:
        return None
    fr = np.asarray(frames, dtype=np.float64)
    if fr.ndim != 2 or fr.shape[0] == 0 or fr.shape[1] == 0:
        return None
    val = float(np.linalg.norm(fr, axis=1).mean())
    return val if math.isfinite(val) else None


def chunk_feature_record(chunk: Any, *, utt_id: Any = None, idx: Any = None, parent_id: Any = None,
                         extra: Optional[dict] = None, utt_key: Optional[str] = None) -> dict:
    """Build one compact JSON-safe feature row from a ``ChunkResult``-like object (read-only)."""
    tokens = getattr(chunk, "tokens", None) or []
    n_tok = len(tokens)
    frames = getattr(chunk, "frames", None)
    norm_mean = frame_norm_mean(frames)
    core = _int_or_none(getattr(chunk, "core", None))
    if core is None and frames is not None:
        fr = np.asarray(frames)
        core = int(fr.shape[0]) if fr.ndim == 2 else None
    js = getattr(chunk, "join_stats", None)
    if not isinstance(js, dict):
        js = None
    joiner = getattr(chunk, "joiner", None)
    if not isinstance(joiner, dict):
        joiner = {}
    if js is not None:
        p_blank = _finite_float(js.get("p_blank_mean"))
        tok_lp = _finite_float(js.get("token_logprob_mean")) if n_tok > 0 else None
        tok_lp_min = _finite_float(js.get("token_logprob_min")) if n_tok > 0 else None
        n_joins = _int_or_none(js.get("n_joins", joiner.get("n_joins")))
        n_blank_joins = _int_or_none(js.get("n_blank_joins", joiner.get("n_blank_joins")))
    else:
        p_blank = None
        tok_lp = None
        tok_lp_min = None
        n_joins = _int_or_none(joiner.get("n_joins"))
        n_blank_joins = _int_or_none(joiner.get("n_blank_joins"))
    frames_advanced = _int_or_none(joiner.get("frames_advanced"))
    core_end = None
    try:
        core_end = _finite_float(chunk.core_end_s)
    except Exception:  # noqa: BLE001 - optional convenience field
        core_end = None
    rec = {
        "chunk_idx": int(getattr(chunk, "chunk")),
        "utt_id": utt_id,
        "idx": idx,
        "parent_id": parent_id,
        "n_tok": int(n_tok),
        "raw_mel_max_db": _finite_float(getattr(chunk, "raw_mel_max", None)),
        "final_frame_norm_mean": norm_mean,
        "joiner_p_blank_mean": p_blank,
        "token_logprob_mean": tok_lp,
        "token_logprob_min": tok_lp_min,
        "core": core,
        "n_joins": n_joins,
        "n_blank_joins": n_blank_joins,
        "frames_advanced": frames_advanced,
        "core_end_s": round(core_end, 4) if core_end is not None else None,
    }
    if utt_key is not None:
        rec["utt_key"] = utt_key
    if extra:
        for k, v in extra.items():
            if k not in rec:
                rec[k] = v
    return _clean(rec)


def build_dump_meta(*, benchmark: str, run_signature: dict, stats_enabled: bool,
                    meta_extra: Optional[dict] = None) -> dict:
    """Metadata written to ``PATH.meta.json`` (run signature + field availability notes)."""
    return {
        "schema": FEATURE_DUMP_SCHEMA,
        "version": FEATURE_DUMP_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "benchmark": str(benchmark),
        "run_signature": run_signature,
        "tdt_join_stats": bool(stats_enabled),
        "row_format": "compact JSONL; one chunk per line in PATH; no header/marker rows in PATH",
        "required_fields": list(REQUIRED_FIELDS),
        "extra_fields": list(EXTRA_FIELDS),
        "field_availability": dict(FIELD_AVAILABILITY),
        "notes": list(NOTES),
        "meta_extra": _clean(meta_extra or {}),
    }


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _scan_jsonl(path: Path) -> tuple[list[dict], list[str], bool]:
    """Read valid JSON-object lines; drop blank/garbage lines; report whether repair is needed."""
    objs: list[dict] = []
    lines: list[str] = []
    changed = False
    if not path.exists():
        return objs, lines, False
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="utf-8", errors="replace")
        changed = True
    if raw and not raw.endswith("\n"):
        changed = True
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:  # noqa: BLE001 - tolerate truncated/corrupt tail
            changed = True
            continue
        if not isinstance(obj, dict):
            changed = True
            continue
        objs.append(obj)
        lines.append(s)
    return objs, lines, changed


def _atomic_write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        if lines:
            f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


class FeatureDumper:
    """Optional per-chunk feature JSONL writer + session callback (default off).

    Typical use in a benchmark::

        dumper = FeatureDumper(path, benchmark="full_libri_bench", run_signature=sig,
                               stats_enabled=True, meta_extra={...})
        dumper.attach(sess, collect_join_stats=True)
        ...per utterance:
        dumper.begin_utterance(utt_id=uid, utt_key=f"{split}:{idx}", idx=idx,
                               parent_id=None, extra={"split": split})
        res = sess.feed_audio(x); fin = sess.finish()
        dumper.end_utterance(list(res.chunks) + list(fin.chunks))
    """

    def __init__(self, path: Any, *, benchmark: str, run_signature: dict,
                 stats_enabled: bool = False, meta_extra: Optional[dict] = None):
        self.path = Path(path).expanduser()
        self.meta_path = Path(str(self.path) + ".meta.json")
        self.done_path = Path(str(self.path) + ".done.jsonl")
        self.meta = build_dump_meta(benchmark=benchmark, run_signature=run_signature,
                                    stats_enabled=stats_enabled, meta_extra=meta_extra)
        self._completed: set[str] = set()
        self._buf: dict[int, dict] = {}
        self._utt: Optional[dict] = None
        self._prev_on_chunk = None
        self._n_rows_written = 0
        self._last_end: Optional[dict] = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._open_and_repair()

    # -- setup / resume ------------------------------------------------------
    def _identity(self, meta: dict) -> dict:
        return {
            "schema": meta.get("schema"),
            "version": meta.get("version"),
            "benchmark": meta.get("benchmark"),
            "run_signature": meta.get("run_signature"),
            "tdt_join_stats": bool(meta.get("tdt_join_stats", False)),
        }

    def _open_and_repair(self) -> None:
        main_has = self.path.exists() and self.path.stat().st_size > 0
        done_has = self.done_path.exists() and self.done_path.stat().st_size > 0
        meta_exists = self.meta_path.exists()
        if meta_exists:
            try:
                old = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"feature dump meta {self.meta_path} is unreadable: {e}") from e
            if not isinstance(old, dict):
                raise RuntimeError(f"feature dump meta {self.meta_path} is not a JSON object")
            a, b = self._identity(old), self._identity(self.meta)
            if a != b:
                raise RuntimeError(
                    f"feature dump {self.path} belongs to a different run/schema: {a} != {b}. "
                    "Use a fresh --feature-dump path (or delete the old dump + its .meta.json/.done.jsonl).")
        elif main_has or done_has:
            raise RuntimeError(
                f"feature dump {self.path} has existing rows but no {self.meta_path.name}; "
                "refusing to mix an unsigned/incomplete dump. Use a fresh --feature-dump path.")
        else:
            tmp = self.meta_path.with_name(self.meta_path.name + ".tmp")
            tmp.write_text(json.dumps(self.meta, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.meta_path)
            return
        # -- resume: validate completed utterances, repair truncated/garbage tail --
        done_objs, done_lines, done_changed = _scan_jsonl(self.done_path)
        done_map: dict[str, tuple[int, str]] = {}
        for obj in done_objs:
            key = obj.get("utt_key")
            nc = obj.get("n_chunks")
            if isinstance(key, str) and isinstance(nc, int) and not isinstance(nc, bool) and nc >= 0:
                if key not in done_map:
                    done_map[key] = (nc, _dumps({"utt_key": key, "n_chunks": nc}))
        rows, row_lines, rows_changed = _scan_jsonl(self.path)
        grouped: dict[str, list[tuple[dict, str]]] = {}
        bad_key_order: list[str] = []
        for obj, line in zip(rows, row_lines):
            key = obj.get("utt_key")
            ci = obj.get("chunk_idx")
            if not isinstance(key, str) or not isinstance(ci, int) or isinstance(ci, bool):
                bad_key_order.append(line)
                rows_changed = True
                continue
            grouped.setdefault(key, []).append((obj, line))
        kept_lines: list[str] = []
        valid_keys: set[str] = set()
        order = [k for k in done_map.keys()]
        for key in order:
            n_expected, _ = done_map[key]
            if key not in grouped:
                if n_expected == 0:
                    valid_keys.add(key)
                continue
            entries = grouped[key]
            idxs = [e[0].get("chunk_idx") for e in entries]
            if len(entries) == n_expected and sorted(idxs) == list(range(n_expected)):
                valid_keys.add(key)
                kept_lines.extend(e[1] for e in sorted(entries, key=lambda e: int(e[0]["chunk_idx"])))
            else:
                rows_changed = True
        for key, entries in grouped.items():
            if key not in valid_keys and key not in done_map:
                rows_changed = True
        if rows_changed:
            _atomic_write_lines(self.path, kept_lines)
        done_changed = done_changed or (set(done_map.keys()) != valid_keys)
        if done_changed:
            done_final = [done_map[k][1] for k in done_map.keys() if k in valid_keys]
            _atomic_write_lines(self.done_path, done_final)
        self._completed = valid_keys

    # -- session integration -------------------------------------------------
    def attach(self, session: Any, *, collect_join_stats: bool = True) -> None:
        """Install ``on_chunk`` on a session (chaining any previous callback) and optionally enable stats."""
        if collect_join_stats:
            if not self.meta.get("tdt_join_stats"):
                raise ValueError("collect_join_stats=True requires FeatureDumper(stats_enabled=True)")
            tdt = getattr(session, "tdt", None)
            if tdt is None:
                raise ValueError("session has no tdt attribute to enable join stats on")
            tdt.collect_join_stats = True
        self._prev_on_chunk = getattr(session, "on_chunk", None)
        session.on_chunk = self.on_chunk

    def begin_utterance(self, *, utt_id: Any, utt_key: str, idx: Any = None,
                        parent_id: Any = None, extra: Optional[dict] = None) -> None:
        """Start buffering rows for one utterance (replaces any unfinished buffer)."""
        self._utt = {
            "utt_id": utt_id,
            "idx": idx,
            "parent_id": parent_id,
            "extra": dict(extra or {}),
            "utt_key": str(utt_key),
        }
        self._buf = {}

    def on_chunk(self, ch: Any) -> None:
        """Read-only ``StatefulParakeetSession.on_chunk`` callback: buffer this chunk's row."""
        if self._utt is None:
            raise RuntimeError("FeatureDumper.begin_utterance() must be called before on_chunk()")
        u = self._utt
        rec = chunk_feature_record(ch, utt_id=u["utt_id"], idx=u["idx"], parent_id=u["parent_id"],
                                   extra=u["extra"], utt_key=u["utt_key"])
        # keyed by chunk_idx: a wave-14 rescue replay overwrites the stale chunk entry
        self._buf[int(rec["chunk_idx"])] = rec
        if self._prev_on_chunk is not None:
            self._prev_on_chunk(ch)

    def end_utterance(self, chunks: Optional[Sequence[Any]] = None) -> int:
        """Flush this utterance's rows (once) and return the number of committed chunk rows.

        ``chunks`` should be the final committed ``ChunkResult`` list for the utterance
        (``res.chunks + fin.chunks``); it selects/orders the committed chunk indices so stale
        pre-rescue chunks are dropped.  Raises if ``chunks`` names a chunk that was never seen
        by ``on_chunk`` (unless it can be reconstructed from the chunk itself).
        """
        u = self._utt
        if u is None:
            raise RuntimeError("FeatureDumper.begin_utterance() was not called")
        utt_key = u["utt_key"]
        rows: list[dict] = []
        if chunks is not None:
            seen: set[int] = set()
            for ch in chunks:
                ci = int(ch.chunk)
                if ci in seen:
                    continue
                seen.add(ci)
                rec = self._buf.get(ci)
                if rec is None:
                    rec = chunk_feature_record(ch, utt_id=u["utt_id"], idx=u["idx"],
                                               parent_id=u["parent_id"], extra=u["extra"],
                                               utt_key=utt_key)
                rows.append(rec)
        else:
            rows = [self._buf[k] for k in sorted(self._buf)]
        written = 0
        skipped = utt_key in self._completed
        if not skipped:
            self._append_rows(rows, utt_key)
            self._completed.add(utt_key)
            written = len(rows)
        self._last_end = {"utt_key": utt_key, "n_rows": len(rows), "written": int(written),
                          "skipped_existing": int(skipped)}
        self._buf = {}
        self._utt = None
        return len(rows)

    def _append_rows(self, rows: Sequence[dict], utt_key: str) -> None:
        if rows:
            payload = "\n".join(_dumps(r) for r in rows) + "\n"
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(payload)
                f.flush()
        done_line = _dumps({"utt_key": utt_key, "n_chunks": len(rows)}) + "\n"
        with self.done_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(done_line)
            f.flush()
        self._n_rows_written += len(rows)

    # -- introspection / lifecycle ------------------------------------------
    @property
    def completed_keys(self) -> set[str]:
        return set(self._completed)

    @property
    def n_rows_written(self) -> int:
        return int(self._n_rows_written)

    @property
    def last_end(self) -> Optional[dict]:
        return None if self._last_end is None else dict(self._last_end)

    def close(self) -> None:
        """No-op (handles are opened per utterance so no flush is ever pending)."""
        return None

    def __enter__(self) -> "FeatureDumper":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
