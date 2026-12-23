#!/usr/bin/env python3
"""Exp 4.1 (M5) - ground-truth sibling streaming benchmark (sherpa-onnx 2.0.4).

Measures NVIDIA single-model native streaming FastConformers on THIS laptop
(i3-1115G4, 2 threads, CPU) and writes one JSON per model/chunk config plus
docs/wave16_single_model/m5_benchmark.md.

Configs (verified GitHub release assets, k2-fsa/sherpa-onnx tag `asr-models`):
  nemotron:160ms  sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2
  nemotron:560ms  sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2
  unified:560ms   sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2
  unified:240ms   (optional) ...streaming-240ms.tar.bz2

Rules honoured by the runner:
  * one checkpoint at a time (run-all: download -> extract -> run -> save JSON -> delete);
  * C: free >= 2.5 GiB checked before every download (DiskPreflightError otherwise);
  * non-promoted archive + unpacked dir removed right after the JSON is saved;
  * every sherpa-onnx / ORT call runs while holding
    %LOCALAPPDATA%/Temp/opencode/heavy_eval.lock via experiments.mtkv_proto.HeavyLock;
  * no module-level sherpa_onnx / ORT / exp1a import (lazy inside functions).
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TMP = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Temp" / "opencode"
WAVE16 = TMP / "wave16"
MODELS_DIR = WAVE16 / "m5_models"
RESULTS_DIR = ROOT / "results"
DOC_PATH = ROOT / "docs" / "wave16_single_model" / "m5_benchmark.md"
STATUS_PATH = WAVE16 / "m5_run_status.json"

SAMPLE_RATE = 16000
FEED_MS_DEFAULT = 100.0
MIN_FREE_GIB = 2.5
MIN_FREE_BYTES = int(round(MIN_FREE_GIB * 1024 ** 3))
RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
URL_VERIFIED_NOTE = ("2026-12-23/24 HEAD 200 + Content-Length == expected on all 4 archives "
                     "(GitHub release tag asr-models)")
PURE_TEST_FILE = "tests/test_exp41_sibling_bench.py"
TEST_RUN_NOTE = "Result: 70 passed in ~2.1 s on 2026-12-24 (pure config + metrics + fake-recognizer pipeline tests)."

REQUIRED_MODEL_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")


@dataclass(frozen=True)
class ModelConfig:
    model_key: str
    chunk_key: str
    model_id: str
    display_name: str
    archive_name: str
    archive_bytes: int
    extract_dir: str
    chunk_nominal_ms: int
    role: str = "required"

    @property
    def key(self) -> str:
        return f"{self.model_key}_{self.chunk_key}"

    @property
    def url(self) -> str:
        return RELEASE_BASE + self.archive_name


def _cfg(model_key, chunk_ms, model_id, display, archive, nbytes, extract_dir, role="required"):
    return ModelConfig(model_key=model_key, chunk_key=f"{int(chunk_ms)}ms", model_id=model_id,
                       display_name=display, archive_name=archive, archive_bytes=int(nbytes),
                       extract_dir=extract_dir, chunk_nominal_ms=int(chunk_ms), role=role)


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "nemotron_160ms": _cfg(
        "nemotron", 160, "nemotron-speech-streaming-en-0.6b",
        "nemotron-speech-streaming-en-0.6b (160 ms, INT8)",
        "sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2",
        463945198, "sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25"),
    "nemotron_560ms": _cfg(
        "nemotron", 560, "nemotron-speech-streaming-en-0.6b",
        "nemotron-speech-streaming-en-0.6b (560 ms, INT8)",
        "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2",
        463945051, "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"),
    "unified_560ms": _cfg(
        "unified", 560, "parakeet-unified-en-0.6b",
        "parakeet-unified-en-0.6b (streaming 560 ms, INT8)",
        "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2",
        501360769, "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms"),
    "unified_240ms": _cfg(
        "unified", 240, "parakeet-unified-en-0.6b",
        "parakeet-unified-en-0.6b (streaming 240 ms, INT8, optional)",
        "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms.tar.bz2",
        501358456, "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms",
        role="optional"),
}
DEFAULT_MODEL_SPECS = ("nemotron:160ms", "nemotron:560ms", "unified:560ms")
REQUIRED_KEYS = tuple(MODEL_CONFIGS[s.replace(":", "_")].key for s in DEFAULT_MODEL_SPECS)
MODEL_ALIASES = {
    "parakeet_unified": "unified", "parakeet-unified": "unified",
    "parakeet-unified-en-0.6b": "unified", "parakeet_unified_en_0.6b": "unified",
    "parakeet_unified_en_0_6b": "unified", "nemotron-speech-streaming-en-0.6b": "nemotron",
    "nemotron_speech_streaming_en_0.6b": "nemotron", "nemotron_streaming": "nemotron",
}
DATASET_ALIASES = {
    "libri90": "libri90", "libri": "libri90", "tv": "tv",
    "earnings22": "earnings22", "earnings": "earnings22", "e22": "earnings22",
    "monsoon20": "monsoon20", "monsoon": "monsoon20",
}

# Exact 22-utterance paced protocol of results/paced_token_latency_u24*.json
# (12 canaries + first 10 Libri90 by exp1a loader order = 245.69 s audio).
U24_CANARY_KEYS = (
    "known:1008", "known:1029", "known:1455", "known:1533", "known:1701", "known:1790",
    "known:258", "known:567", "test-clean:1630", "test-clean_long:319",
    "test-other:2702", "test-other_long:354",
)
U24_LIBRI90_KEYS = (
    "test-clean:0", "test-clean:43", "test-clean:86", "test-clean:129", "test-clean:172",
    "test-clean:215", "test-clean:258", "test-clean:301", "test-clean:344", "test-clean:387",
)
U24_PACED_AUDIO_S = 245.69  # raw-mel-frame seconds (T_mel * 10 ms) stored in paced_token_latency_u24.json
U24_PACED_AUDIO_TOL_S = 0.5  # exact-sample duration is 245.515 s (frame rounding differs by 0.175 s)


class DiskPreflightError(RuntimeError):
    """C: free space below the mandatory 2.5 GiB pre-download threshold."""


class DownloadError(RuntimeError):
    """Archive URL/size/validation failure."""


# ---------------------------------------------------------------------------
# small utilities / config handling
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _existing_parent(path) -> Path:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def free_bytes(path, free_fn: Optional[Callable] = None) -> int:
    if free_fn is not None:
        return int(free_fn(path))
    return int(shutil.disk_usage(str(_existing_parent(path))).free)


def disk_preflight(path, *, min_free_bytes: int = MIN_FREE_BYTES, free_fn=None) -> dict:
    fb = free_bytes(path, free_fn=free_fn)
    need = int(min_free_bytes)
    if fb < need:
        raise DiskPreflightError(
            f"free space {fb / 2 ** 30:.3f} GiB at {_existing_parent(path)} < required "
            f"{need / 2 ** 30:.3f} GiB (>= {MIN_FREE_GIB} GiB hard preflight before every download)")
    return {"free_bytes": fb, "free_gib": round(fb / 2 ** 30, 3), "min_free_bytes": need}


def parse_model_spec(spec: str) -> ModelConfig:
    s = str(spec).strip().lower().replace(" ", "")
    if ":" in s:
        mk, ck = s.split(":", 1)
    elif "/" in s:
        mk, ck = s.split("/", 1)
    elif "_" in s:
        mk, ck = s.rsplit("_", 1)
    else:
        raise ValueError(f"model spec must be <model>:<chunk>ms (got {spec!r}); valid: {', '.join(DEFAULT_MODEL_SPECS)}")
    mk = MODEL_ALIASES.get(mk, mk)
    if not ck.endswith("ms"):
        ck = ck + "ms"
    cfg = MODEL_CONFIGS.get(f"{mk}_{ck}")
    if cfg is None:
        raise ValueError(f"unknown model/chunk spec {spec!r}; valid: {', '.join(MODEL_CONFIGS)}")
    return cfg


def parse_model_specs(specs: str) -> list[ModelConfig]:
    out = []
    for tok in str(specs or "").split(","):
        if tok.strip():
            c = parse_model_spec(tok)
            if c not in out:
                out.append(c)
    if not out:
        raise ValueError("no model specs given")
    return out


def parse_dataset_list(datasets: str) -> list[str]:
    out: list[str] = []
    for tok in str(datasets or "").split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t not in DATASET_ALIASES:
            raise ValueError(f"unknown dataset {tok!r}; valid: libri90,tv,earnings22,monsoon20")
        c = DATASET_ALIASES[t]
        if c not in out:
            out.append(c)
    return out


def result_filename(cfg: ModelConfig) -> str:
    return f"wave16_m5_{cfg.key}.json"


def result_path(cfg: ModelConfig, results_dir=RESULTS_DIR) -> Path:
    return Path(results_dir) / result_filename(cfg)


def _write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def git_info(repo: Path = ROOT) -> dict:
    import subprocess
    out = {"git_sha": None, "git_dirty": None}
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["git_sha"] = r.stdout.strip()
        r = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["git_dirty"] = bool(r.stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return out


def _sherpa_metadata_version() -> Optional[str]:
    try:
        from importlib import metadata
        return metadata.version("sherpa-onnx")
    except Exception:  # noqa: BLE001
        return None


def find_model_files(root) -> Optional[dict]:
    """Locate encoder/decoder/joiner/tokens under root (depth <= 2). None if incomplete."""
    root = Path(root)
    if not root.exists():
        return None
    cands = [root] + sorted(p for p in root.rglob("*")
                             if p.is_dir() and 1 <= len(p.relative_to(root).parts) <= 2)
    for d in cands:
        tokens = d / "tokens.txt"
        if not (tokens.is_file() and tokens.stat().st_size > 0):
            continue
        picked = {}
        for kind in ("encoder", "decoder", "joiner"):
            exact = d / f"{kind}.int8.onnx"
            if exact.is_file() and exact.stat().st_size > 0:
                picked[kind] = exact
            else:
                alt = sorted(p for p in d.glob(f"{kind}*.onnx") if p.is_file() and p.stat().st_size > 0)
                if alt:
                    picked[kind] = alt[0]
        if len(picked) == 3:
            return {"dir": d, "tokens": tokens, **picked}
    return None


def resolve_model_files(cfg: ModelConfig, models_dir=MODELS_DIR) -> Optional[dict]:
    return find_model_files(Path(models_dir) / cfg.extract_dir)


def config_payload(cfg: ModelConfig, threads: int = 2, model_info: Optional[dict] = None) -> dict:
    info = model_info or {}
    files = info.get("files") or {}
    return {
        "key": cfg.key, "model_key": cfg.model_key, "chunk_key": cfg.chunk_key,
        "model_id": cfg.model_id, "display_name": cfg.display_name,
        "chunk_nominal_ms": int(cfg.chunk_nominal_ms), "url": cfg.url,
        "archive_name": cfg.archive_name, "archive_bytes": int(cfg.archive_bytes),
        "archive_sha256": info.get("sha256"), "model_dir": info.get("model_dir"),
        "model_files": files, "threads": int(threads), "provider": "cpu",
    }


# ---------------------------------------------------------------------------
# URL verification / download / extract / cleanup
# ---------------------------------------------------------------------------
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def _http_head(url: str, timeout: float = 30.0):
    """HEAD with manual redirect following (never falls back to GET/body download)."""
    opener = urllib.request.build_opener(_NoRedirect())
    cur = url
    for _ in range(8):
        req = urllib.request.Request(cur, method="HEAD", headers={"User-Agent": "frost-asr-m5/1.0"})
        try:
            with opener.open(req, timeout=timeout) as resp:
                return int(resp.getcode()), {str(k).lower(): v for k, v in resp.headers.items()}, cur
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location") if e.headers else None
                if not loc:
                    raise DownloadError(f"redirect {e.code} without Location for {cur}")
                cur = urllib.parse.urljoin(cur, loc)
                continue
            return int(e.code), {str(k).lower(): v for k, v in (e.headers or {}).items()}, cur
    raise DownloadError(f"too many redirects for {url}")


def verify_url(cfg: ModelConfig, *, head_fn: Optional[Callable] = None, timeout: float = 30.0) -> dict:
    fn = head_fn or (lambda u: _http_head(u, timeout=timeout))
    status, headers, final_url = fn(cfg.url)
    hdr = {str(k).lower(): v for k, v in dict(headers).items()}
    cl = hdr.get("content-length")
    cl_int = int(cl) if cl is not None and str(cl).strip().isdigit() else None
    ok = int(status) == 200 and cl_int == int(cfg.archive_bytes)
    return {"url": cfg.url, "status": int(status), "content_length": cl_int,
            "expected_bytes": int(cfg.archive_bytes), "ok": bool(ok), "final_url": final_url}


def _safe_extract_tar(archive_path, dest_dir) -> list[str]:
    """Stream-extract .tar.bz2 with path-traversal/symlink rejection; returns member names."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    names: list[str] = []
    with tarfile.open(str(archive_path), "r:bz2") as tf:
        for m in tf.getmembers():
            name = str(m.name).replace("\\", "/")
            if name.startswith("/") or name.startswith("../") or "/../" in name or name == "..":
                raise ValueError(f"unsafe tar member path: {name!r}")
            target = (root / name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"tar member escapes destination: {name!r}")
            if m.issym() or m.islnk():
                raise ValueError(f"unexpected link member in tar: {name!r}")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is None:
                    raise ValueError(f"cannot read tar member {name!r}")
                with open(target, "wb") as f:
                    shutil.copyfileobj(src, f)
                names.append(name)
    return names


def download_and_extract(cfg: ModelConfig, *, models_dir=MODELS_DIR, min_free_bytes: int = MIN_FREE_BYTES,
                         free_fn=None, head_fn=None, extract_fn=None, log: Callable = print,
                         timeout: float = 120.0) -> dict:
    """Preflight >=2.5 GiB -> HEAD verify -> download -> sha256 -> extract -> delete archive."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    pre = disk_preflight(models_dir, min_free_bytes=min_free_bytes, free_fn=free_fn)
    ver = verify_url(cfg, head_fn=head_fn)
    if not ver["ok"]:
        raise DownloadError(
            f"URL verification failed for {cfg.url}: status={ver['status']} "
            f"content-length={ver['content_length']} expected={cfg.archive_bytes}")
    archive_path = models_dir / cfg.archive_name
    part = archive_path.with_name(archive_path.name + ".part")
    target_dir = models_dir / cfg.extract_dir
    h = hashlib.sha256()
    got = 0
    t0 = time.perf_counter()
    last_log = 0.0
    log(f"[m5] downloading {cfg.archive_name} ({cfg.archive_bytes / 2 ** 20:.1f} MiB) ...")
    try:
        req = urllib.request.Request(cfg.url, headers={"User-Agent": "frost-asr-m5/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                elapsed = time.perf_counter() - t0
                if elapsed - last_log >= 15.0:
                    log(f"[m5]   {got / 2 ** 20:.1f}/{cfg.archive_bytes / 2 ** 20:.1f} MiB "
                        f"({got / 2 ** 20 / max(elapsed, 1e-9):.1f} MiB/s)")
                    last_log = elapsed
        if got != int(cfg.archive_bytes):
            raise DownloadError(f"downloaded {got} bytes for {cfg.archive_name}, expected {cfg.archive_bytes}")
        os.replace(part, archive_path)
        log(f"[m5] downloaded in {time.perf_counter() - t0:.1f}s; extracting ...")
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        (extract_fn or _safe_extract_tar)(archive_path, models_dir)
    except Exception:
        for p in (part, archive_path):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise
    # Archive is redundant once extraction succeeded; delete immediately to protect C: free space.
    try:
        archive_path.unlink()
    except OSError:
        pass
    files = resolve_model_files(cfg, models_dir)
    if files is None:
        files = find_model_files(models_dir)
    if files is None:
        raise DownloadError(f"extracted {cfg.archive_name} but model files were not found under {models_dir}")
    file_info = {}
    for k in ("tokens", "encoder", "decoder", "joiner"):
        p = Path(files[k])
        file_info[k] = {"path": str(p), "name": p.name, "bytes": int(p.stat().st_size)}
    try:
        free_after = free_bytes(models_dir, free_fn=free_fn)
    except Exception:  # noqa: BLE001
        free_after = None
    return {
        "sha256": h.hexdigest(), "archive_bytes": got, "archive_name": cfg.archive_name,
        "archive_deleted_after_extract": not archive_path.exists(),
        "model_dir": str(Path(files["dir"])), "files": file_info,
        "downloaded": True, "download_s": round(time.perf_counter() - t0, 3),
        "free_bytes_before": pre["free_bytes"], "free_gib_before": pre["free_gib"],
        "free_gib_after": None if free_after is None else round(free_after / 2 ** 30, 3),
        "url_verification": ver,
    }


def model_info_existing(cfg: ModelConfig, models_dir=MODELS_DIR) -> Optional[dict]:
    files = resolve_model_files(cfg, models_dir)
    if files is None:
        return None
    file_info = {}
    for k in ("tokens", "encoder", "decoder", "joiner"):
        p = Path(files[k])
        file_info[k] = {"path": str(p), "name": p.name, "bytes": int(p.stat().st_size)}
    return {"sha256": None, "archive_bytes": None, "archive_name": cfg.archive_name,
            "archive_deleted_after_extract": not (Path(models_dir) / cfg.archive_name).exists(),
            "model_dir": str(Path(files["dir"])), "files": file_info, "downloaded": False,
            "free_gib_before": None, "free_gib_after": None}


def remove_model_artifacts(cfg: ModelConfig, *, models_dir=MODELS_DIR, model_dir=None) -> dict:
    models_dir = Path(models_dir)
    dirs = [models_dir / cfg.extract_dir]
    if model_dir:
        d = Path(model_dir)
        if d.resolve() != dirs[0].resolve():
            dirs.append(d)
    out = {"dir": False, "archive": False, "removed": []}
    for d in dirs:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            out["removed"].append(str(d))
            if not d.exists():
                out["dir"] = True
    for p in (models_dir / cfg.archive_name, models_dir / (cfg.archive_name + ".part")):
        if p.exists():
            try:
                p.unlink()
                out["archive"] = True
            except OSError:
                pass
    return out


# ---------------------------------------------------------------------------
# pure metrics aggregation
# ---------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear/type-7 percentile (matches experiments/paced_token_latency.py)."""
    xs = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not xs:
        return None
    q = float(q)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0,1], got {q}")
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])


def time_stats(values: Sequence[float]) -> dict:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "n": len(xs),
        "mean": round(sum(xs) / len(xs), 9),
        "p50": round(float(percentile(xs, 0.50)), 9),
        "p95": round(float(percentile(xs, 0.95)), 9),
        "max": round(max(xs), 9),
    }


def new_token_events(prev_n: int, tokens: Sequence, timestamps: Sequence, visible_wall_s: float,
                     rate: float = 1.0, *, chunk: Optional[int] = None) -> tuple[list[dict], int]:
    """Events for tokens first visible at ``visible_wall_s``; lag = wall - token_t / rate.

    Streaming greedy RNN-T only appends tokens; if the token list shrinks (revision) no
    events are emitted and the caller resynchronises ``prev_n``. Tokens without a timestamp
    are ignored (they still count toward the returned length).
    """
    n = len(tokens)
    prev_n = int(prev_n)
    if n < prev_n:
        return [], n
    m = min(n, len(timestamps))
    wall = float(visible_wall_s)
    rate = float(rate)
    if rate <= 0.0:
        raise ValueError(f"rate must be > 0, got {rate}")
    out = []
    for i in range(max(0, prev_n), m):
        t_s = float(timestamps[i])
        ev = {"index": i, "piece": str(tokens[i]), "t_s": round(t_s, 6),
              "wall_s": round(wall, 6), "lag_s": round(wall - t_s / rate, 6)}
        if chunk is not None:
            ev["chunk"] = int(chunk)
        out.append(ev)
    return out, n


def aggregate_unpaced_rows(rows: Sequence[dict]) -> dict:
    audio = sum(float(r.get("audio_s") or 0.0) for r in rows)
    compute = sum(float(r.get("compute_s") or 0.0) for r in rows)
    wall = sum(float(r.get("wall_s") or 0.0) for r in rows)
    dec_ms = [float(x) for r in rows for x in (r.get("decode_ms") or [])]
    acc_ms = [float(x) for r in rows for x in (r.get("accept_ms") or [])]
    return {
        "n_utts": len(rows), "audio_s": round(audio, 6), "compute_s": round(compute, 6),
        "wall_s": round(wall, 6),
        "compute_rtf": round(compute / audio, 6) if audio > 0 else None,
        "e2e_rtf": round(wall / audio, 6) if audio > 0 else None,
        "n_decode_calls": len(dec_ms), "chunk_ms": time_stats(dec_ms),
        "accept_ms": time_stats(acc_ms),
        "n_tokens": sum(int(r.get("n_tokens") or 0) for r in rows),
        "empty_utts": sum(1 for r in rows if not str(r.get("text") or "").strip()),
    }


def aggregate_paced_rows(rows: Sequence[dict]) -> dict:
    ttfts = [float(r["ttft_s"]) for r in rows if r.get("ttft_s") is not None]
    toks = [t for r in rows for t in (r.get("tokens") or [])]
    lags = [float(t["lag_s"]) for t in toks if t.get("lag_s") is not None]
    dec_ms = [float(x) for r in rows for x in (r.get("decode_ms") or [])]
    eos = [r.get("eos_finalize_s") for r in rows if r.get("eos_finalize_s") is not None]
    audio = sum(float(r.get("audio_s") or 0.0) for r in rows)
    comp = sum(float(r.get("compute_s") or 0.0) for r in rows)
    wall = sum(float(r.get("wall_s") or 0.0) for r in rows)
    ts, ls, cs, es = time_stats(ttfts), time_stats(lags), time_stats(dec_ms), time_stats(eos)
    return {
        "status": "MEASURED" if rows else "NOT_MEASURED",
        "n_utts": len(rows), "audio_s": round(audio, 6), "compute_s": round(comp, 6),
        "wall_s": round(wall, 6),
        "compute_rtf": round(comp / audio, 6) if audio > 0 else None,
        "e2e_rtf": round(wall / audio, 6) if audio > 0 else None,
        "ttft_p50": ts["p50"], "ttft_p95": ts["p95"], "ttft_s_stats": ts,
        "wall_lag_p50": ls["p50"], "wall_lag_p95": ls["p95"], "wall_lag_s_stats": ls,
        "n_tokens": len(toks), "chunk_ms": cs, "decode_calls": len(dec_ms),
        "eos_finalize_s_stats": es,
        "empty_utts": sum(1 for r in rows if r.get("empty")),
        "max_feed_lateness_s": round(max([float(r.get("max_feed_lateness_s") or 0.0) for r in rows], default=0.0), 6),
        "late_feed_count": sum(int(r.get("late_feed_count") or 0) for r in rows),
    }


def _load_exp1a():
    from experiments import exp1a_lookahead as e1a
    return e1a


def score_asr_rows(refs: Sequence[str], hyps: Sequence[str], *, wn=None,
                   wer_counts_fn: Optional[Callable] = None) -> dict:
    """Whisper-proxy (exp1a.wer_counts) + frost.wer corpus WER. Percent stored as fractions."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs/hyps length mismatch: {len(refs)} != {len(hyps)}")
    from frost.wer import _edit_distance, normalize as frost_norm
    if wer_counts_fn is None:
        e1a = _load_exp1a()
        if wn is None:
            wn = e1a.get_whisper_normalizer()
        wer_counts_fn = lambda r, h: e1a.wer_counts(r, h, wn)  # noqa: E731
    w_edits = w_words = w_pen = zero = 0
    f_edits = f_words = 0
    for ref, hyp in zip(refs, hyps):
        ref = str(ref or "")
        hyp = str(hyp or "")
        c = wer_counts_fn(ref, hyp)
        w_edits += int(c["edits"])
        w_words += int(c["words"])
        w_pen += int(c.get("penalty", 0) or 0)
        if int(c["words"]) == 0:
            zero += 1
        fr = frost_norm(ref).split()
        fh = frost_norm(hyp).split()
        f_edits += int(_edit_distance(fr, fh))
        f_words += len(fr)
    return {
        "whisper": {"edits": w_edits, "words": w_words, "penalty": w_pen, "zero_ref_utts": zero,
                    "wer": round(w_edits / w_words, 6) if w_words else None},
        "frost": {"edits": f_edits, "words": f_words,
                  "wer": round(f_edits / f_words, 6) if f_words else None},
    }


def _first_measured_chunk(datasets: dict):
    for name in ("libri90", "tv", "earnings22", "monsoon20"):
        ds = datasets.get(name) or {}
        if ds.get("status") == "MEASURED" and ds.get("chunk_ms"):
            return ds["chunk_ms"], f"unpaced_{name}"
    return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}, None


def build_summary(result: dict) -> dict:
    ds = result.get("datasets") or {}
    lat = result.get("latency") or {}
    rt = result.get("runtime") or {}
    s = {
        "rss_before_mb": rt.get("rss_before_mb"), "rss_load_mb": rt.get("rss_load_mb"),
        "rss_load_delta_mb": rt.get("rss_load_delta_mb"), "rss_peak_mb": rt.get("rss_peak_mb"),
        "load_s": rt.get("load_s"),
    }
    if lat.get("status") == "MEASURED" and int(lat.get("n_utts") or 0) > 0:
        cms = lat.get("chunk_ms") or {}
        s.update({
            "chunk_ms_p50": cms.get("p50"), "chunk_ms_p95": cms.get("p95"), "chunk_ms_max": cms.get("max"),
            "chunk_ms_source": ("paced_u24_paced22" if lat.get("protocol") == "u24_paced22" else "paced"),
            "rtf": lat.get("compute_rtf"),
            "rtf_definition": "compute_rtf = accept+decode compute / audio on paced latency set (100 ms feed, rate 1.0)",
            "e2e_rtf_paced": lat.get("e2e_rtf"),
            "ttft_p50_s": lat.get("ttft_p50"), "ttft_p95_s": lat.get("ttft_p95"),
            "wall_lag_p50_s": lat.get("wall_lag_p50"), "wall_lag_p95_s": lat.get("wall_lag_p95"),
        })
    else:
        cms, src = _first_measured_chunk(ds)
        audio = sum(float((d or {}).get("audio_s") or 0.0) for d in ds.values() if (d or {}).get("status") == "MEASURED")
        comp = sum(float((d or {}).get("compute_s") or 0.0) for d in ds.values() if (d or {}).get("status") == "MEASURED")
        s.update({
            "chunk_ms_p50": cms.get("p50"), "chunk_ms_p95": cms.get("p95"), "chunk_ms_max": cms.get("max"),
            "chunk_ms_source": src, "rtf": round(comp / audio, 6) if audio > 0 else None,
            "rtf_definition": "compute_rtf pooled over measured unpaced datasets (no paced run)",
            "e2e_rtf_paced": None, "ttft_p50_s": None, "ttft_p95_s": None,
            "wall_lag_p50_s": None, "wall_lag_p95_s": None,
        })

    def dsget(name):
        return ds.get(name) or {}

    l90, tv, e22, mon = dsget("libri90"), dsget("tv"), dsget("earnings22"), dsget("monsoon20")
    s["libri90_whisper_wer"] = (l90.get("wer_whisper") or {}).get("wer") if l90.get("status") == "MEASURED" else None
    s["libri90_frost_wer"] = (l90.get("wer_frost") or {}).get("wer") if l90.get("status") == "MEASURED" else None
    s["libri90_compute_rtf"] = l90.get("compute_rtf") if l90.get("status") == "MEASURED" else None
    s["libri90_chunk_ms_p50"] = (l90.get("chunk_ms") or {}).get("p50") if l90.get("status") == "MEASURED" else None
    s["tv_whisper_wer"] = (tv.get("wer_whisper") or {}).get("wer") if tv.get("status") == "MEASURED" else None
    s["tv_frost_wer"] = (tv.get("wer_frost") or {}).get("wer") if tv.get("status") == "MEASURED" else None
    oasr = (e22.get("oasr") or {}).get("oasr_official") if e22.get("status") == "MEASURED" else None
    s["earnings22_oasr_pooled_wer"] = (oasr or {}).get("pooled_wer") if oasr else None
    s["earnings22_oasr_dw_wer"] = (oasr or {}).get("duration_weighted_wer") if oasr else None
    s["earnings22_n_chunks"] = e22.get("n_chunks") if e22.get("status") == "MEASURED" else None
    s["monsoon20_whisper_wer"] = (mon.get("wer_whisper") or {}).get("wer") if mon.get("status") == "MEASURED" else None
    s["monsoon20_status"] = mon.get("status", "NOT_MEASURED")
    s["monsoon20_reason"] = mon.get("reason")
    s["datasets_measured"] = sorted(k for k, v in ds.items() if (v or {}).get("status") == "MEASURED")
    return s


def merge_result(existing: Optional[dict], *, config_payload: dict, datasets_update: Optional[dict] = None,
                 latency_update: Optional[dict] = None, runtime_update: Optional[dict] = None,
                 run_record: Optional[dict] = None, timestamp: Optional[str] = None) -> dict:
    """Merge a new run into an existing per-config result JSON (refuses config mixing)."""
    if existing is None:
        base = {
            "schema_version": 1, "experiment_id": "exp41_sibling_stream_bench", "track": "M5",
            "measurement_label": "NOT_RUN", "model": copy.deepcopy(config_payload),
            "datasets": {}, "latency": {"status": "NOT_MEASURED", "reason": "paced latency not run"},
            "runs": [],
        }
    else:
        base = copy.deepcopy(existing)
        old_key = (base.get("model") or {}).get("key")
        new_key = config_payload.get("key")
        if old_key is not None and old_key != new_key:
            raise ValueError(f"existing result belongs to {old_key!r}, not {new_key!r}; use --fresh or a new --out-json")
        base["model"] = copy.deepcopy(config_payload)
        base.setdefault("datasets", {})
        base.setdefault("runs", [])
    if datasets_update:
        base["datasets"].update(copy.deepcopy(datasets_update))
    if latency_update is not None:
        base["latency"] = copy.deepcopy(latency_update)
    if runtime_update is not None:
        base["runtime"] = copy.deepcopy(runtime_update)
    if run_record:
        base["runs"].append(copy.deepcopy(run_record))
    base["summary"] = build_summary(base)
    any_measured = (any((v or {}).get("status") == "MEASURED" for v in base["datasets"].values())
                    or (base.get("latency") or {}).get("status") == "MEASURED")
    base["measurement_label"] = "MEASURED" if any_measured else "NOT_RUN"
    base["updated_at_iso"] = timestamp or now_iso()
    return base


# ---------------------------------------------------------------------------
# process RSS + run-status file
# ---------------------------------------------------------------------------
def rss_snapshot() -> dict:
    try:
        import psutil
        p = psutil.Process()
        mi = p.memory_info()
        out = {"rss_mb": round(float(mi.rss) / 2 ** 20, 3),
               "peak_rss_mb": round(float(getattr(mi, "peak_wset", mi.rss)) / 2 ** 20, 3)}
        try:
            out["uss_mb"] = round(float(p.memory_full_info().uss) / 2 ** 20, 3)
        except Exception:  # noqa: BLE001
            pass
        return out
    except Exception:  # noqa: BLE001
        try:
            import resource
            mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
            return {"rss_mb": round(mb, 3), "peak_rss_mb": round(mb, 3)}
        except Exception:  # noqa: BLE001
            return {"rss_mb": None, "peak_rss_mb": None}


def load_status(path=STATUS_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def update_status_file(config_key: str, status: str, reason: str = "", *, path=STATUS_PATH,
                       extra: Optional[dict] = None) -> dict:
    doc = load_status(path)
    doc.setdefault("configs", {})
    entry = {"status": str(status), "reason": str(reason), "updated_at_iso": now_iso()}
    if extra:
        entry.update(extra)
    doc["configs"][config_key] = entry
    doc["updated_at_iso"] = now_iso()
    _write_json(Path(path), doc)
    return doc


def collect_environment_status(models_dir=MODELS_DIR) -> dict:
    lock_path = TMP / "heavy_eval.lock"
    lock = {"path": str(lock_path), "present": lock_path.exists()}
    if lock_path.exists():
        try:
            st = lock_path.stat() if not lock_path.is_dir() else None
            mtime = st.st_mtime if st is not None else lock_path.stat().st_mtime
            lock["mtime_iso"] = _dt.datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds")
            lock["age_s"] = round(max(0.0, time.time() - mtime), 1)
        except OSError:
            pass
    try:
        disk_gib = round(shutil.disk_usage(str(_existing_parent(models_dir))).free / 2 ** 30, 3)
    except OSError:
        disk_gib = None
    return {"timestamp_iso": now_iso(), "lock": lock, "disk_free_gib": disk_gib,
            "sherpa_onnx_version": _sherpa_metadata_version(),
            "python": platform.python_version(), "platform": platform.platform()}


# ---------------------------------------------------------------------------
# dataset loaders (reuse exp1a metadata/parquet helpers; int16 audio cache under wave16)
# ---------------------------------------------------------------------------
def _to_int16(x) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x, dtype=np.float32) * 32768.0), -32768, 32767).astype(np.int16)


def _from_int16(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.int16).astype(np.float32) / 32768.0, dtype=np.float32)


def _cache_load_audio(name: str, keys: list, builder: Callable, cache_dir=None) -> list[dict]:
    cdir = Path(cache_dir) if cache_dir is not None else WAVE16
    cdir.mkdir(parents=True, exist_ok=True)
    npz_path = cdir / f"m5_audio_{name}.npz"
    meta_path = cdir / f"m5_audio_{name}_meta.json"
    cached: dict = {}
    if npz_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(npz_path, allow_pickle=False) as z:
                for i, m in enumerate(meta):
                    k = f"a_{i}"
                    if k in z:
                        cached[str(m["key"])] = {**m, "audio": np.asarray(z[k], dtype=np.int16)}
        except Exception:  # noqa: BLE001
            cached = {}
    missing = [k for k in keys if k not in cached]
    if missing:
        for it in builder(missing):
            cached[str(it["key"])] = {**it, "audio": _to_int16(it["audio"])}
        keys_all = [k for k in keys if k in cached] + [k for k in cached if k not in set(keys)]
        meta_out, arrs = [], {}
        for i, k in enumerate(keys_all):
            it = cached[k]
            meta_out.append({kk: it.get(kk) for kk in ("key", "ref", "dur_s", "set", "idx", "group")
                             if it.get(kk) is not None})
            arrs[f"a_{i}"] = np.ascontiguousarray(it["audio"], dtype=np.int16)
        np.savez(npz_path, **arrs)
        meta_path.write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")
    missing_after = [k for k in keys if k not in cached]
    if missing_after:
        raise KeyError(f"audio cache {name} missing keys: {missing_after[:5]}")
    out = []
    for k in keys:
        it = cached[k]
        out.append({"key": k, "ref": str(it.get("ref") or ""), "dur_s": float(it.get("dur_s") or 0.0),
                    "set": it.get("set"), "idx": it.get("idx"), "group": it.get("group", ""),
                    "audio": _from_int16(it["audio"])})
    return out


def load_libri90_audio(keys: Optional[Sequence[str]] = None, limit: Optional[int] = None,
                       cache_dir=None) -> list[dict]:
    e1a = _load_exp1a()
    meta = e1a._libri_meta_items(TMP / "wave9_wavefront" / "meta_libri90.json", key_field="set_idx")
    by_key = {m["key"]: m for m in meta}
    if keys is not None:
        want = [str(k) for k in keys]
        bad = [k for k in want if k not in by_key]
        if bad:
            raise KeyError(f"unknown libri90 keys: {bad[:5]}")
    else:
        want = [m["key"] for m in meta]
    if limit:
        want = want[:int(limit)]

    def build(mk):
        ms = [by_key[k] for k in mk]
        rows = {}
        for split in sorted({m["set"] for m in ms}):
            rows[split] = e1a._parquet_rows(split, [m["idx"] for m in ms if m["set"] == split])
        out = []
        for m in ms:
            row = rows[m["set"]][m["idx"]]
            x = np.ascontiguousarray(row["audio"], dtype=np.float32)
            out.append({"key": m["key"], "ref": m.get("ref") or row["text"],
                        "dur_s": round(len(x) / float(SAMPLE_RATE), 3), "set": m["set"], "idx": m["idx"],
                        "group": m.get("group", ""), "audio": x})
        return out

    return _cache_load_audio("libri90", want, build, cache_dir)


def load_canaries_audio(keys: Optional[Sequence[str]] = None, limit: Optional[int] = None,
                        cache_dir=None) -> list[dict]:
    e1a = _load_exp1a()
    items = e1a.load_dataset_items(ROOT, TMP, "canaries", keys=list(keys) if keys is not None else None,
                                   cache_dir=Path(TMP) / "wave15")
    if limit:
        items = items[:int(limit)]
    by_key = {it["key"]: it for it in items}
    want = [it["key"] for it in items]
    for k in want:
        if by_key[k].get("set") is None or by_key[k].get("idx") is None:
            raise KeyError(f"canary {k!r} metadata lacks set/idx; cannot load audio")

    def build(mk):
        ms = [by_key[k] for k in mk]
        rows = {}
        for split in sorted({m["set"] for m in ms}):
            rows[split] = e1a._parquet_rows(split, [m["idx"] for m in ms if m["set"] == split])
        out = []
        for m in ms:
            row = rows[m["set"]][m["idx"]]
            x = np.ascontiguousarray(row["audio"], dtype=np.float32)
            out.append({"key": m["key"], "ref": m.get("ref") or row["text"],
                        "dur_s": round(len(x) / float(SAMPLE_RATE), 3), "set": m["set"], "idx": m["idx"],
                        "group": m.get("group", ""), "audio": x})
        return out

    return _cache_load_audio("canaries", want, build, cache_dir)


def load_tv_audio() -> dict:
    """TV file + ref via exp1a loader (raw-mel cache carries the canonical reference)."""
    import soundfile as sf
    e1a = _load_exp1a()
    items = e1a.load_dataset_items(ROOT, TMP, "tv")
    it = items[0]
    wav = ROOT / "testing_video_english_16k.wav"
    if not wav.exists():
        raise FileNotFoundError(f"TV wav missing: {wav}")
    x, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    if int(sr) != SAMPLE_RATE:
        raise ValueError(f"TV wav sample rate {sr} != {SAMPLE_RATE}")
    x = np.ascontiguousarray(x, dtype=np.float32)
    return {"key": "tv", "ref": str(it.get("ref") or ""), "dur_s": round(len(x) / float(SAMPLE_RATE), 3),
            "set": "tv", "idx": 0, "group": "tv", "audio": x}


def _resample16(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x[:, 0]
    if int(sr) == SAMPLE_RATE:
        return np.ascontiguousarray(x, dtype=np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr), SAMPLE_RATE)
    return np.ascontiguousarray(resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32))


def load_monsoon20_audio(base=None, limit: int = 20) -> tuple[list[dict], dict]:
    """Returns (items, status). Audio lives at %LOCALAPPDATA%/Temp/opencode/monsoon (refs.json + *.wav)."""
    import soundfile as sf
    base = Path(base) if base is not None else TMP / "monsoon"
    refs_path = base / "refs.json"
    if not base.exists():
        return [], {"status": "NOT_MEASURED", "reason": f"Monsoon20 audio directory absent: {base}", "path": str(base)}
    if not refs_path.exists():
        return [], {"status": "NOT_MEASURED", "reason": f"Monsoon20 refs.json absent: {refs_path}", "path": str(base)}
    wavs = sorted(base.glob("*.wav"))[:int(limit or 20)]
    if not wavs:
        return [], {"status": "NOT_MEASURED", "reason": f"Monsoon20 directory has no .wav files: {base}", "path": str(base)}
    try:
        raw_refs = json.loads(refs_path.read_text(encoding="utf-8-sig"))
        refs = {str(r["id"]): str(r["text"]) for r in raw_refs}
    except Exception as e:  # noqa: BLE001
        return [], {"status": "NOT_MEASURED", "reason": f"Monsoon20 refs.json unreadable: {e}", "path": str(base)}
    items = []
    for i, w in enumerate(wavs):
        x, sr = sf.read(str(w), dtype="float32", always_2d=False)
        x = _resample16(x, int(sr))
        items.append({"key": str(w.stem), "ref": refs.get(w.stem, ""), "dur_s": round(len(x) / float(SAMPLE_RATE), 3),
                      "set": "monsoon20", "idx": i, "group": "monsoon20", "audio": x})
    return items, {"status": "MEASURED", "path": str(base), "n_wavs": len(wavs), "n_refs": len(refs)}


def load_u24_paced_items(cache_dir=None) -> list[dict]:
    """12 canaries + 10 Libri90 = exact 22-utterance / 245.69 s U24 paced protocol."""
    can = load_canaries_audio(keys=U24_CANARY_KEYS, cache_dir=cache_dir)
    lib = load_libri90_audio(keys=U24_LIBRI90_KEYS, cache_dir=cache_dir)
    items = [{**it, "dataset": "canaries"} for it in can] + [{**it, "dataset": "libri90"} for it in lib]
    n = len(items)
    audio_s = sum(float(it["dur_s"]) for it in items)
    if n != 22 or abs(audio_s - U24_PACED_AUDIO_S) > U24_PACED_AUDIO_TOL_S:
        raise RuntimeError(
            f"U24 paced protocol mismatch: n={n} audio_s={audio_s:.3f} (expected 22 utts, {U24_PACED_AUDIO_S:.2f}+/-{U24_PACED_AUDIO_TOL_S} s)")
    return items


def load_paced_items(paced_datasets: str, *, libri90_limit: Optional[int] = None, limit: int = 0,
                     cache_dir=None) -> list[dict]:
    spec = str(paced_datasets or "").strip().lower()
    if spec in ("", "none", "off", "0"):
        return []
    if spec == "u24_paced22":
        return load_u24_paced_items(cache_dir=cache_dir)
    items: list[dict] = []
    for ds in parse_dataset_list(spec):
        if ds == "libri90":
            its = load_libri90_audio(limit=(libri90_limit if libri90_limit is not None else (limit or None)),
                                     cache_dir=cache_dir)
        elif ds == "tv":
            its = [load_tv_audio()]
        elif ds == "monsoon20":
            its, status = load_monsoon20_audio()
            if status.get("status") != "MEASURED":
                continue
        elif ds == "earnings22":
            raise ValueError("earnings22 is not supported as a paced dataset")
        else:  # pragma: no cover
            raise ValueError(ds)
        items.extend({**it, "dataset": ds} for it in its)
    if limit:
        items = items[:int(limit)]
    return items


# ---------------------------------------------------------------------------
# sherpa-onnx runners (lazy import; called ONLY while holding HeavyLock)
# ---------------------------------------------------------------------------
def _import_sherpa():
    import sherpa_onnx
    return sherpa_onnx


def build_recognizer(model_files: dict, *, threads: int = 2, debug: bool = False) -> tuple[object, float]:
    so = _import_sherpa()
    t0 = time.perf_counter()
    rec = so.OnlineRecognizer.from_transducer(
        tokens=str(model_files["tokens"]), encoder=str(model_files["encoder"]),
        decoder=str(model_files["decoder"]), joiner=str(model_files["joiner"]),
        num_threads=int(threads), sample_rate=SAMPLE_RATE, feature_dim=80,
        decoding_method="greedy_search", enable_endpoint_detection=False,
        provider="cpu", debug=bool(debug))
    return rec, time.perf_counter() - t0


def run_unpaced_utterance(rec, audio, *, feed_ms: float = FEED_MS_DEFAULT, key: str = "",
                          dataset: str = "") -> dict:
    """Unpaced fixed-quantum feed; chunk_ms = wall time of each decode_stream call."""
    x = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    if x.ndim != 1:
        raise ValueError(f"audio must be mono 1-D, got shape {x.shape}")
    audio_s = len(x) / float(SAMPLE_RATE)
    step = max(1, int(round(float(feed_ms) * SAMPLE_RATE / 1000.0)))
    s = rec.create_stream()
    decode_ms: list[float] = []
    accept_ms: list[float] = []
    t0 = time.perf_counter()
    for i in range(0, len(x), step):
        piece = x[i:i + step]
        ta = time.perf_counter()
        s.accept_waveform(SAMPLE_RATE, piece)
        accept_ms.append(1000.0 * (time.perf_counter() - ta))
        while rec.is_ready(s):
            td = time.perf_counter()
            rec.decode_stream(s)
            decode_ms.append(1000.0 * (time.perf_counter() - td))
    tf = time.perf_counter()
    s.input_finished()
    while rec.is_ready(s):
        td = time.perf_counter()
        rec.decode_stream(s)
        decode_ms.append(1000.0 * (time.perf_counter() - td))
    finish_s = time.perf_counter() - tf
    res = rec.get_result_all(s)
    wall_s = time.perf_counter() - t0
    text = str(getattr(res, "text", "") or "").strip()
    toks = list(getattr(res, "tokens", []) or [])
    compute_s = (sum(decode_ms) + sum(accept_ms)) / 1000.0 + finish_s
    return {"key": str(key), "dataset": str(dataset), "audio_s": round(audio_s, 6),
            "wall_s": round(wall_s, 6), "compute_s": round(compute_s, 6),
            "finish_s": round(finish_s, 6), "n_decode_calls": len(decode_ms),
            "decode_ms": decode_ms, "accept_ms": accept_ms, "n_tokens": len(toks), "text": text}


def run_paced_utterance(rec, audio, *, feed_ms: float = FEED_MS_DEFAULT, rate: float = 1.0,
                        key: str = "", dataset: str = "", clock: Callable = time.perf_counter,
                        sleep: Callable = time.sleep) -> dict:
    """Real-time paced feed matching the U24 paced protocol (absolute deadlines).

    feed block k (ending at sample ``end``) is scheduled at ``t0 + end/16000/rate``.
    Token lag = visible wall time (after decode_stream + get_result_all return) - token
    timestamp / rate. TTFT = first token visible wall time - stream start.
    """
    x = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    if x.ndim != 1:
        raise ValueError(f"audio must be mono 1-D, got shape {x.shape}")
    rate = float(rate)
    feed_ms = float(feed_ms)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"rate must be finite and > 0, got {rate}")
    if not math.isfinite(feed_ms) or feed_ms <= 0.0:
        raise ValueError(f"feed_ms must be finite and > 0, got {feed_ms}")
    audio_s = len(x) / float(SAMPLE_RATE)
    step = max(1, int(round(feed_ms * SAMPLE_RATE / 1000.0)))
    s = rec.create_stream()
    t0 = float(clock())
    tokens_seen = 0
    events: list[dict] = []
    decode_ms: list[float] = []
    accept_ms: list[float] = []
    compute_s = 0.0
    max_late = 0.0
    late_count = 0
    n_regress = 0
    dec_count = 0

    def capture():
        nonlocal tokens_seen, n_regress, dec_count
        r = rec.get_result_all(s)
        vis = float(clock()) - t0
        toks = list(getattr(r, "tokens", []) or [])
        ts = list(getattr(r, "timestamps", []) or [])
        if len(toks) < tokens_seen:
            n_regress += 1
            tokens_seen = len(toks)
        ev, tokens_seen = new_token_events(tokens_seen, toks, ts, vis, rate, chunk=dec_count)
        events.extend(ev)
        dec_count += 1

    pos = 0
    for i in range(0, len(x), step):
        end = min(len(x), i + step)
        scheduled = end / float(SAMPLE_RATE) / rate
        target = t0 + scheduled
        now = float(clock())
        if target > now:
            sleep(target - now)
        start = float(clock())
        late = max(0.0, start - target)
        if late > 0.001:
            late_count += 1
        max_late = max(max_late, late)
        piece = x[pos:end]
        pos = end
        ta = time.perf_counter()
        s.accept_waveform(SAMPLE_RATE, piece)
        accept_ms.append(1000.0 * (time.perf_counter() - ta))
        while rec.is_ready(s):
            td = time.perf_counter()
            rec.decode_stream(s)
            decode_ms.append(1000.0 * (time.perf_counter() - td))
            capture()
        compute_s += float(clock()) - start

    finish0 = float(clock())
    s.input_finished()
    while rec.is_ready(s):
        td = time.perf_counter()
        rec.decode_stream(s)
        decode_ms.append(1000.0 * (time.perf_counter() - td))
        capture()
    final_res = rec.get_result_all(s)
    if len(getattr(final_res, "tokens", []) or []) > tokens_seen:
        capture()
        final_res = rec.get_result_all(s)
    finish1 = float(clock())
    finish_s = finish1 - finish0
    compute_s += finish_s
    wall_s = finish1 - t0
    text = str(getattr(final_res, "text", "") or "").strip()
    ttft = float(events[0]["wall_s"]) if events else None
    return {
        "key": str(key), "dataset": str(dataset), "audio_s": round(audio_s, 6),
        "wall_s": round(wall_s, 6), "compute_s": round(compute_s, 6),
        "eos_finalize_s": round(finish_s, 6), "ttft_s": ttft,
        "n_tokens": len(events), "tokens": events, "text": text, "empty": not bool(text),
        "decode_ms": decode_ms, "accept_ms": accept_ms,
        "n_regressions": n_regress, "max_feed_lateness_s": round(max_late, 6),
        "late_feed_count": late_count,
    }


def _slim_unpaced_row(r: dict) -> dict:
    return {
        "key": r["key"], "ref": r.get("ref", ""), "text": r["text"], "audio_s": r["audio_s"],
        "wall_s": r["wall_s"], "compute_s": r["compute_s"], "n_decode_calls": r["n_decode_calls"],
        "n_tokens": r["n_tokens"], "chunk_ms": time_stats(r.get("decode_ms") or []),
        "accept_ms": time_stats(r.get("accept_ms") or []), "empty": not bool(str(r.get("text") or "").strip()),
    }


def run_dataset_unpaced(rec, items: Sequence[dict], dataset_name: str, *, feed_ms: float = FEED_MS_DEFAULT,
                        wn=None, progress_every: int = 10) -> dict:
    rows = []
    t_start = time.perf_counter()
    for i, it in enumerate(items):
        row = run_unpaced_utterance(rec, it["audio"], feed_ms=feed_ms, key=it["key"], dataset=dataset_name)
        row["ref"] = it.get("ref", "")
        rows.append(row)
        if progress_every and ((i + 1) % progress_every == 0 or i + 1 == len(items)):
            print(f"[m5:{dataset_name}] {i + 1}/{len(items)} audio={sum(r['audio_s'] for r in rows):.1f}s "
                  f"compute={sum(r['compute_s'] for r in rows):.1f}s text={row['text'][:60]!r}", flush=True)
    wer = score_asr_rows([r.get("ref", "") for r in rows], [r["text"] for r in rows], wn=wn)
    agg = aggregate_unpaced_rows(rows)
    out = {"status": "MEASURED", **agg, "wer_whisper": wer["whisper"], "wer_frost": wer["frost"],
           "scorer": "whisper_proxy (exp1a.wer_counts) + frost.wer.corpus", "feed_ms": float(feed_ms),
           "wall_total_s": round(time.perf_counter() - t_start, 3),
           "utterances": [_slim_unpaced_row(r) for r in rows]}
    print(f"[m5:{dataset_name}] DONE n={out['n_utts']} audio={out['audio_s']:.1f}s rtf={out['compute_rtf']} "
          f"chunk_p50={out['chunk_ms']['p50']}ms p95={out['chunk_ms']['p95']}ms whistle_wer={out['wer_whisper']['wer']} "
          f"frost_wer={out['wer_frost']['wer']}", flush=True)
    return out


def run_paced_dataset(rec, items: Sequence[dict], *, dataset_label: str, feed_ms: float, rate: float,
                      threads: int, protocol: str = "u24_paced22") -> dict:
    rows = []
    for i, it in enumerate(items):
        row = run_paced_utterance(rec, it["audio"], feed_ms=feed_ms, rate=rate, key=it["key"],
                                  dataset=str(it.get("dataset", dataset_label)))
        row["ref"] = it.get("ref", "")
        row["lag_stats"] = time_stats([t["lag_s"] for t in row["tokens"]])
        rows.append(row)
        print(f"[m5:paced] {i + 1}/{len(items)} {row['key']}: TTFT={row['ttft_s']}s "
              f"lag_p50={row['lag_stats']['p50']} lag_p95={row['lag_stats']['p95']} "
              f"tokens={row['n_tokens']} compute={row['compute_s']:.2f}s", flush=True)
    agg = aggregate_paced_rows(rows)
    slim = []
    for r in rows:
        s = {k: v for k, v in r.items() if k not in ("decode_ms", "accept_ms")}
        s["chunk_ms"] = time_stats(r.get("decode_ms") or [])
        s["accept_ms"] = time_stats(r.get("accept_ms") or [])
        slim.append(s)
    out = {"status": agg["status"], **agg, "protocol": protocol, "datasets": dataset_label,
           "feed_ms": float(feed_ms), "rate": float(rate), "threads": int(threads),
           "clock": "time.perf_counter",
           "lag_definition": "token visible wall_s - token audio t_s / rate; visible = after decode_stream + get_result_all; rate=1.0",
           "ttft_definition": "first token-visible wall timestamp minus stream start (stream creation excluded)",
           "ttft_p50_s": agg["ttft_p50"], "ttft_p95_s": agg["ttft_p95"],
           "wall_lag_p50_s": agg["wall_lag_p50"], "wall_lag_p95_s": agg["wall_lag_p95"],
           "utterances": slim}
    print(f"[m5:paced] DONE ttft_p50={out['ttft_p50']} lag_p50={out['wall_lag_p50']} lag_p95={out['wall_lag_p95']} "
          f"rtf={out['compute_rtf']} chunk_ms_p50={out['chunk_ms']['p50']} chunk_ms_p95={out['chunk_ms']['p95']}",
          flush=True)
    return out


def run_earnings22_dataset(rec, *, cache_dir=None, limit: int = 0, feed_ms: float = FEED_MS_DEFAULT,
                           rows_jsonl=None, progress_every: int = 20) -> dict:
    """Reuse earnings22_aa_bench metadata/audio loaders; OASR scoring via score_earnings22_official."""
    from experiments import earnings22_aa_bench as e22
    cache = Path(cache_dir) if cache_dir is not None else TMP / "earnings22_aa_chunked"
    chunks, parents = e22.ensure_metadata(cache)
    chunk_pids = sorted({c["parent_id"] for c in chunks})
    parent_order = {pid: i for i, pid in enumerate(chunk_pids)}
    chunks.sort(key=lambda c: (parent_order[c["parent_id"]], int(c["chunk_index"])))
    if limit:
        chunks = chunks[:int(limit)]
    audio_paths = e22.ensure_audio(cache, chunks, workers=4)
    rows = []
    t_start = time.perf_counter()
    for i, c in enumerate(chunks):
        x = e22.read_audio(audio_paths[c["file_name"]])
        row = run_unpaced_utterance(rec, x, feed_ms=feed_ms, key=str(c["file_name"]), dataset="earnings22")
        row["parent_id"] = c["parent_id"]
        row["chunk_index"] = int(c["chunk_index"])
        row["dur_s"] = float(c["duration"])
        rows.append(row)
        if progress_every and ((i + 1) % progress_every == 0 or i + 1 == len(chunks)):
            print(f"[m5:earnings22] {i + 1}/{len(chunks)} audio={sum(r['audio_s'] for r in rows):.0f}s "
                  f"text={row['text'][:60]!r}", flush=True)
    score_rows = [{"parent_id": r["parent_id"], "chunk_index": r["chunk_index"], "dur_s": r["dur_s"],
                   "text": r["text"], "key": r["key"]} for r in rows]
    if rows_jsonl is not None:
        p = Path(rows_jsonl)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in score_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from experiments import score_earnings22_official as se22
    scored = se22.score_run(score_rows, parents, text_field="text", label="m5")
    agg = aggregate_unpaced_rows(rows)
    out = {"status": "MEASURED", **agg, "oasr": scored, "n_chunks": len(rows),
           "n_parents": len({r["parent_id"] for r in rows}), "audio_h": round(agg["audio_s"] / 3600.0, 4),
           "scorer": "OASR official (normalizer + kaldialign merge_compounds=True) via experiments/score_earnings22_official.py",
           "feed_ms": float(feed_ms), "wall_total_s": round(time.perf_counter() - t_start, 3),
           "rows_jsonl": None if rows_jsonl is None else str(rows_jsonl),
           "utterances": [{"key": r["key"], "parent_id": r["parent_id"], "chunk_index": r["chunk_index"],
                           "dur_s": r["dur_s"], "text": r["text"], "audio_s": r["audio_s"],
                           "compute_s": r["compute_s"],
                           "chunk_ms": time_stats(r.get("decode_ms") or [])} for r in rows]}
    o = scored["oasr_official"]
    print(f"[m5:earnings22] DONE chunks={len(rows)} parents={out['n_parents']} audio={agg['audio_s']:.1f}s "
          f"rtf={agg['compute_rtf']} OASR pooled={o['pooled_wer']} dw={o['duration_weighted_wer']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# report rendering (docs/wave16_single_model/m5_benchmark.md)
# ---------------------------------------------------------------------------
DEFAULT_BASELINES: dict = {
    "u24": {
        "label": "U24 (parakeet-tdt-0.6b-v2, Q16/A24)", "source": "results/paced_token_latency_u24.json",
        "ttft_p50_s": 3.391, "ttft_p95_s": 3.62035, "wall_lag_p50_s": 2.585, "wall_lag_p95_s": 3.2844,
        "rtf": 0.176287, "e2e_rtf": 1.046156,
        "chunk_ms": {"p50": 186.0057, "p95": 312.45462, "max": 1188.4638},
        "n_utts": 22, "audio_s": 245.69,
    },
    "u24h14": {
        "label": "U24H14 (parakeet-tdt-0.6b-v2, H14)", "source": "results/paced_token_latency_u24h14.json",
        "ttft_p50_s": 2.703, "ttft_p95_s": 2.87035, "wall_lag_p50_s": 2.496, "wall_lag_p95_s": 3.2782,
        "rtf": 0.158899, "e2e_rtf": 1.033184,
        "chunk_ms": {"p50": 164.2327, "p95": 288.74048, "max": 1251.006},
        "n_utts": 22, "audio_s": 245.69,
    },
}


def load_baselines(results_dir=RESULTS_DIR) -> dict:
    out = copy.deepcopy(DEFAULT_BASELINES)
    for k, fname in (("u24", "paced_token_latency_u24.json"), ("u24h14", "paced_token_latency_u24h14.json")):
        p = Path(results_dir) / fname
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            l = d.get("latency_s") or {}
            c = d.get("compute") or {}
            ds = d.get("dataset") or {}
            out[k].update({
                "ttft_p50_s": l.get("ttft_p50", out[k]["ttft_p50_s"]),
                "ttft_p95_s": l.get("ttft_p95", out[k]["ttft_p95_s"]),
                "wall_lag_p50_s": l.get("token_lag_p50", l.get("spine_lag_p50", out[k]["wall_lag_p50_s"])),
                "wall_lag_p95_s": l.get("token_lag_p95", l.get("spine_lag_p95", out[k]["wall_lag_p95_s"])),
                "rtf": c.get("compute_rtf", out[k]["rtf"]),
                "e2e_rtf": c.get("e2e_rtf", out[k]["e2e_rtf"]),
                "chunk_ms": {"p50": c.get("chunk_ms_p50", out[k]["chunk_ms"]["p50"]),
                             "p95": c.get("chunk_ms_p95", out[k]["chunk_ms"]["p95"]),
                             "max": c.get("chunk_ms_max", out[k]["chunk_ms"]["max"])},
                "n_utts": ds.get("n_utts", out[k]["n_utts"]), "audio_s": ds.get("audio_s", out[k]["audio_s"]),
                "feed_ms": (d.get("config") or {}).get("feed_ms"),
                "rate": (d.get("config") or {}).get("rate"),
                "threads": (d.get("runtime") or {}).get("threads"),
            })
        except Exception as e:  # noqa: BLE001
            print(f"[m5:report] warning: could not parse {p}: {e}", flush=True)
    return out


def _fmt(v, nd: int = 3, dash: str = "—") -> str:
    if v is None:
        return dash
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return dash


def _fmt_pct(v, nd: int = 3, dash: str = "—") -> str:
    if v is None:
        return dash
    try:
        return f"{100.0 * float(v):.{nd}f}%"
    except (TypeError, ValueError):
        return dash


def _fmt_chunk(cm: Optional[dict], nd: int = 1) -> str:
    if not cm or cm.get("p50") is None:
        return "—"
    return f"{_fmt(cm.get('p50'), nd)} / {_fmt(cm.get('p95'), nd)} / {_fmt(cm.get('max'), nd)}"


def _dataset_measured(res: dict, name: str) -> bool:
    return ((res.get("datasets") or {}).get(name) or {}).get("status") == "MEASURED"


def render_markdown(results: dict, baselines: dict, statuses: Optional[dict] = None,
                    status_meta: Optional[dict] = None) -> str:
    statuses = statuses or {}
    status_meta = status_meta or {}
    env = status_meta.get("environment") or {}
    L: list[str] = []
    L.append("# Wave-16 M5 — Single-Model Native Streaming Sibling Benchmark (Phase 4)")
    L.append("")
    L.append(f"Generated: {now_iso()} by `experiments/exp41_sibling_stream_bench.py report`.")
    L.append("")
    L.append("Ground-truth CPU/RAM/WER benchmark of NVIDIA's single-model native streaming FastConformers "
             "(`nemotron-speech-streaming-en-0.6b` INT8 at 160 ms and 560 ms, `parakeet-unified-en-0.6b` "
             "streaming export) on this laptop, via `sherpa-onnx 2.0.4`, for apples-to-apples comparison "
             "against the measured `parakeet-tdt-0.6b-v2` (`U24` / `U24H14`) numbers.")
    L.append("")
    L.append("## Apples-to-apples comparison table")
    L.append("")
    L.append("WER columns are percentages (Whisper-proxy / `frost.wer`). `chunk_ms` = per `decode_stream` call "
             "(encoder chunk + greedy decoder + feature extract) p50 / p95 / max. "
             "RTF = `compute_rtf` = accept+decode compute / audio on the paced latency protocol (same definition "
             "as the U24 baseline rows).")
    L.append("")
    L.append("| Config | chunk_ms p50 / p95 / max | RTF | TTFT p50 (s) | paced wall_lag p50 / p95 (s) | "
             "RSS load / peak (MiB) | Libri90 WER (Whisper / frost) | TV WER (Whisper / frost) | "
             "Earnings22 OASR pooled | Monsoon20 | Status |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for bkey in ("u24", "u24h14"):
        b = baselines[bkey]
        L.append(
            f"| {b['label']} | {_fmt_chunk(b.get('chunk_ms'))} | {_fmt(b.get('rtf'), 4)} | "
            f"{_fmt(b.get('ttft_p50_s'), 3)} | {_fmt(b.get('wall_lag_p50_s'), 3)} / {_fmt(b.get('wall_lag_p95_s'), 3)} | "
            "— | — | — | — | — | MEASURED (reference) |")
    for key, cfg in MODEL_CONFIGS.items():
        res = results.get(key)
        if res is None:
            st = statuses.get(key) or {}
            status_txt = str(st.get("status") or "NOT_RUN")
            if status_txt == "MEASURED":
                status_txt = "NOT_RUN (stale status; no result JSON)"
            L.append(f"| {cfg.display_name} | — | — | — | — | — | — | — | — | — | {status_txt} |")
            continue
        s = res.get("summary") or {}
        cms = {"p50": s.get("chunk_ms_p50"), "p95": s.get("chunk_ms_p95"), "max": s.get("chunk_ms_max")}
        l90 = f"{_fmt_pct(s.get('libri90_whisper_wer'))} / {_fmt_pct(s.get('libri90_frost_wer'))}"
        tv = f"{_fmt_pct(s.get('tv_whisper_wer'))} / {_fmt_pct(s.get('tv_frost_wer'))}"
        e22_cell = _fmt_pct(s.get("earnings22_oasr_pooled_wer")) if _dataset_measured(res, "earnings22") else "NOT_RUN"
        if _dataset_measured(res, "monsoon20"):
            mon_cell = _fmt_pct(s.get("monsoon20_whisper_wer"))
        else:
            mon_cell = "NOT_MEASURED"
        rss = f"{_fmt(s.get('rss_load_mb'), 1)} / {_fmt(s.get('rss_peak_mb'), 1)}"
        measured = bool(s.get("datasets_measured")) or s.get("ttft_p50_s") is not None
        if not measured:
            status_txt = "NOT_RUN"
        elif s.get("ttft_p50_s") is None:
            status_txt = "MEASURED (no paced)"
        else:
            status_txt = "MEASURED"
        L.append(
            f"| {cfg.display_name} | {_fmt_chunk(cms)} | {_fmt(s.get('rtf'), 4)} | {_fmt(s.get('ttft_p50_s'), 3)} | "
            f"{_fmt(s.get('wall_lag_p50_s'), 3)} / {_fmt(s.get('wall_lag_p95_s'), 3)} | {rss} | {l90} | {tv} | "
            f"{e22_cell} | {mon_cell} | {status_txt} |")
    L.append("")
    L.append("Reference offline int8 anchor (`parakeet-tdt-0.6b-v2`, from the master plan): RTF `0.0634`, "
             "Libri90 Whisper WER `2.4471%`. `U24`/`U24H14` reference rows come from "
             "`results/paced_token_latency_u24.json` / `results/paced_token_latency_u24h14.json` "
             "(22 utterances = 12 canaries + first 10 Libri90 = 245.69 s, 100 ms feed, rate 1.0, 2 threads).")
    L.append("")
    L.append("## Protocol definitions")
    L.append("")
    L.append("- **chunk_ms**: wall time of one `rec.decode_stream(stream)` call, milliseconds; "
             "p50/p95/max are linear type-7 percentiles pooled over all decode calls of the stated dataset set. "
             "`chunk_ms` in the summary uses the paced `u24_paced22` run when present, otherwise the first measured "
             "unpaced dataset (`libri90` preferred).")
    L.append("- **RTF**: `compute_rtf = (accept_waveform + decode_stream + input_finished compute) / audio_s`; "
             "sleep/pacing is excluded. `e2e_rtf` includes pacing (= ~1.0+ when the model keeps up in real time).")
    L.append("- **Paced TTFT / wall_lag**: identical pacing to `paced_token_latency.py` (`u24_paced22`: 12 canaries + "
             "10 Libri90 = 22 utts; the baseline JSON reports 245.69 s of raw-mel frames, exact-sample audio is "
             "245.52 s; 100 ms feed quantum; absolute monotonic deadlines at rate 1.0; 2 threads). "
             "TTFT = first token visible wall time minus stream start (stream creation excluded). "
             "wall_lag = token visible wall time (after `decode_stream` + `get_result_all` return) minus the "
             "token's `sherpa-onnx` audio timestamp / rate. Percentiles pooled over tokens (TTFT over utterances).")
    L.append("- **RSS**: process working set in MiB from `psutil` (`rss_load` = after recognizer construction; "
             "`rss_peak` = `peak_wset` process-lifetime peak on Windows).")
    L.append("- **Libri90 / TV WER**: Whisper-proxy via `exp1a_lookahead.wer_counts` (vendored EnglishTextNormalizer) "
             "and `frost.wer.corpus_wer` (frost normalizer), fractions stored in JSON, shown as % here.")
    L.append("- **Earnings22 OASR**: 341 chunks / 6 parents (1.917 h audio); chunk hypotheses concatenated per "
             "parent_id and scored with `experiments/score_earnings22_official.py` "
             "(vendored Open ASR Leaderboard normalizer + `kaldialign` `merge_compounds=True`).")
    L.append("- **Monsoon20**: measured only if audio exists at `%LOCALAPPDATA%\\Temp\\opencode\\monsoon` "
             "(`refs.json` + `*.wav`); otherwise `NOT_MEASURED` with the exact reason.")
    L.append("")
    L.append("## Per-config detail")
    L.append("")
    any_res = False
    for key, cfg in MODEL_CONFIGS.items():
        res = results.get(key)
        if res is None:
            continue
        any_res = True
        m = res.get("model") or {}
        s = res.get("summary") or {}
        rt = res.get("runtime") or {}
        L.append(f"### {cfg.display_name} (`results/{result_filename(cfg)}`)")
        L.append("")
        L.append(f"- URL: `{cfg.url}` ({cfg.archive_bytes:,} bytes); archive sha256: `{m.get('archive_sha256')}`; "
                 f"model_dir: `{m.get('model_dir')}`")
        if rt:
            L.append(f"- runtime: sherpa-onnx `{rt.get('sherpa_onnx_version')}`, python `{rt.get('python')}`, "
                     f"threads `{rt.get('threads')}`, load `{_fmt(rt.get('load_s'), 2)} s`, "
                     f"lock wait `{_fmt(rt.get('lock_wait_s'), 2)} s`, contention={rt.get('contention_flag')}, "
                     f"RSS before/load/peak MiB `{_fmt(rt.get('rss_before_mb'), 1)}` / "
                     f"`{_fmt(rt.get('rss_load_mb'), 1)}` / `{_fmt(rt.get('rss_peak_mb'), 1)}`")
        for ds_name in ("libri90", "tv", "earnings22", "monsoon20"):
            ds = (res.get("datasets") or {}).get(ds_name)
            if ds is None:
                continue
            if ds.get("status") != "MEASURED":
                L.append(f"- **{ds_name}**: `{ds.get('status')}` — {ds.get('reason', '')}")
                continue
            line = (f"- **{ds_name}**: n={ds.get('n_utts', ds.get('n_chunks'))} audio={_fmt(ds.get('audio_s'), 2)} s "
                    f"compute_rtf={_fmt(ds.get('compute_rtf'), 4)} e2e_rtf={_fmt(ds.get('e2e_rtf'), 4)} "
                    f"chunk_ms p50/p95/max={_fmt_chunk(ds.get('chunk_ms'))}")
            if ds_name in ("libri90", "tv", "monsoon20"):
                line += (f" Whisper WER={_fmt_pct((ds.get('wer_whisper') or {}).get('wer'))} "
                         f"({(ds.get('wer_whisper') or {}).get('edits')}/{(ds.get('wer_whisper') or {}).get('words')}) "
                         f"frost WER={_fmt_pct((ds.get('wer_frost') or {}).get('wer'))} "
                         f"({(ds.get('wer_frost') or {}).get('edits')}/{(ds.get('wer_frost') or {}).get('words')})")
            if ds_name == "earnings22":
                o = (ds.get("oasr") or {}).get("oasr_official") or {}
                lw = (ds.get("oasr") or {}).get("legacy_whisper_naive") or {}
                fw = (ds.get("oasr") or {}).get("frost_wer") or {}
                line += (f" n_chunks={ds.get('n_chunks')} n_parents={ds.get('n_parents')} "
                         f"OASR pooled={_fmt_pct(o.get('pooled_wer'))} dur-weighted={_fmt_pct(o.get('duration_weighted_wer'))} "
                         f"(edits {o.get('total_edits')}/{o.get('ref_len')} I{o.get('ins')}/D{o.get('del')}/S{o.get('sub')}) "
                         f"legacy-whisper pooled={_fmt_pct(lw.get('pooled_wer'))} frost pooled={_fmt_pct(fw.get('pooled_wer'))} "
                         f"rows_jsonl=`{ds.get('rows_jsonl')}`")
            L.append(line)
        lat = res.get("latency") or {}
        if lat.get("status") == "MEASURED":
            L.append(f"- **paced latency** (`{lat.get('protocol')}`, n={lat.get('n_utts')}, audio={_fmt(lat.get('audio_s'), 2)} s, "
                     f"feed={lat.get('feed_ms')} ms, rate={lat.get('rate')}): TTFT p50/p95 = "
                     f"`{_fmt(lat.get('ttft_p50'), 3)}` / `{_fmt(lat.get('ttft_p95'), 3)}` s; wall_lag p50/p95 = "
                     f"`{_fmt(lat.get('wall_lag_p50'), 3)}` / `{_fmt(lat.get('wall_lag_p95'), 3)}` s; tokens={lat.get('n_tokens')}; "
                     f"compute_rtf={_fmt(lat.get('compute_rtf'), 4)}; e2e_rtf={_fmt(lat.get('e2e_rtf'), 4)}; "
                     f"chunk_ms p50/p95/max={_fmt_chunk(lat.get('chunk_ms'))}; eos_finalize p50={_fmt((lat.get('eos_finalize_s_stats') or {}).get('p50'), 3)} s; "
                     f"late_feeds={lat.get('late_feed_count')}, max_late={_fmt(lat.get('max_feed_lateness_s'), 3)} s")
        else:
            L.append(f"- **paced latency**: `{lat.get('status', 'NOT_MEASURED')}` — {lat.get('reason', '')}")
        cl = res.get("cleanup") or {}
        if cl:
            L.append(f"- cleanup: promoted={cl.get('promoted')}, archive_deleted={cl.get('archive_deleted', cl.get('archive'))}, "
                     f"model_dir_deleted={cl.get('model_dir_deleted', cl.get('dir'))}")
        if res.get("notes"):
            L.append(f"- notes: {res.get('notes')}")
        L.append("")
    if not any_res:
        L.append("No `results/wave16_m5_*.json` files exist yet; all Nemo configs are `NOT_RUN` (see Run status).")
        L.append("")
    L.append("## Run status and blockers")
    L.append("")
    lock = env.get("lock") or {}
    if lock:
        L.append(f"- environment: lock `{lock.get('path')}` present=`{lock.get('present')}` "
                 f"mtime=`{lock.get('mtime_iso')}` age_s=`{lock.get('age_s')}`; "
                 f"C: free=`{env.get('disk_free_gib')}` GiB; sherpa-onnx metadata version=`{env.get('sherpa_onnx_version')}`")
    for key, cfg in MODEL_CONFIGS.items():
        st = statuses.get(key) or {}
        if results.get(key) is not None:
            continue
        if not st and cfg.role == "optional":
            st = {"status": "NOT_RUN", "reason": "optional config not requested (e.g. --models unified:240ms)"}
        L.append(f"- **{cfg.display_name}** (`{key}`): `{st.get('status') or 'NOT_RUN'}`"
                 + (f" — {st.get('reason')}" if st.get("reason") else ""))
    for line in status_meta.get("notes") or []:
        L.append(f"- {line}")
    L.append("")
    L.append("## Monsoon20")
    L.append("")
    mon_reasons = []
    for key, res in results.items():
        ds = (res.get("datasets") or {}).get("monsoon20") or {}
        if ds.get("status") != "MEASURED":
            mon_reasons.append(f"`{key}`: {ds.get('reason', 'not measured')}")
    if not mon_reasons:
        mon_reasons.append(f"`NOT_MEASURED` — audio directory absent: `{TMP / 'monsoon'}` (no `refs.json` / `*.wav`)")
    for r in sorted(set(mon_reasons)):
        L.append(f"- {r}")
    L.append("")
    L.append("## Verified model URLs")
    L.append("")
    L.append("| Config | Archive | Bytes | URL |")
    L.append("|---|---|---:|---|")
    for key, cfg in MODEL_CONFIGS.items():
        L.append(f"| {key} | `{cfg.archive_name}` | {cfg.archive_bytes:,} | {cfg.url} |")
    L.append("")
    L.append(f"URL verification: {URL_VERIFIED_NOTE}.")
    L.append("")
    L.append("## Exact commands")
    L.append("")
    L.append("```powershell")
    L.append('cd "C:\\Users\\Keshav suthar\\Desktop\\frost-asr"')
    L.append("# plan / preflight only (no download, no inference):")
    L.append("python experiments/exp41_sibling_stream_bench.py plan --check-data")
    L.append("# full protocol, one checkpoint at a time (lock acquired inside; downloads inside lock):")
    L.append('python experiments/exp41_sibling_stream_bench.py run-all --models "nemotron:160ms,nemotron:560ms,unified:560ms" '
             "--datasets libri90,tv,earnings22,monsoon20 --paced-datasets u24_paced22 --threads 2 --lock-max-wait 3600")
    L.append("# minimal required run (Libri90 + TV accuracy, u24_paced22 latency for U24-comparable TTFT/lag/RTF):")
    L.append('python experiments/exp41_sibling_stream_bench.py run-all --models "nemotron:160ms,nemotron:560ms" '
             "--datasets libri90,tv --paced-datasets u24_paced22 --threads 2")
    L.append("# Earnings22 follow-up only (merges into the existing per-config JSON; non-promoted model deleted again):")
    L.append('python experiments/exp41_sibling_stream_bench.py run-all --models "nemotron:160ms,nemotron:560ms" '
             "--datasets earnings22 --paced-datasets none --threads 2")
    L.append("# regenerate this document from results/wave16_m5_*.json:")
    L.append("python experiments/exp41_sibling_stream_bench.py report")
    L.append("# pure unit tests:")
    L.append(f"python -m pytest -q {PURE_TEST_FILE}")
    L.append("```")
    L.append("")
    L.append("## Tests")
    L.append("")
    L.append(f"- `{PURE_TEST_FILE}`: pure config + metrics aggregation tests (no sherpa/ORT inference, no network, "
             f"no heavy lock, no sleeps). {TEST_RUN_NOTE}")
    L.append("")
    return "\n".join(L) + "\n"


def generate_report(*, results_dir=RESULTS_DIR, doc_path=DOC_PATH, status_path=STATUS_PATH) -> Path:
    results_dir = Path(results_dir)
    results: dict = {}
    for key, cfg in MODEL_CONFIGS.items():
        p = result_path(cfg, results_dir)
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if (doc.get("model") or {}).get("key") == key:
                results[key] = doc
            else:
                print(f"[m5:report] warning: {p} model.key != {key}; ignored", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[m5:report] warning: could not parse {p}: {e}", flush=True)
    status_doc = load_status(status_path)
    if status_doc:
        status_doc["environment"] = collect_environment_status()
        notes = status_doc.setdefault("notes", [])
        defaults = [
            "sherpa-onnx 2.0.4 is installed in this environment (the harness does not run pip install).",
            f"Model archive URLs verified: {URL_VERIFIED_NOTE}; archive bytes match the GitHub release asset sizes.",
        ]
        for n in defaults:
            if n not in notes:
                notes.append(n)
        _write_json(Path(status_path), status_doc)
    md = render_markdown(results, load_baselines(results_dir), status_doc.get("configs") or {},
                         status_meta=status_doc)
    doc_path = Path(doc_path)
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(md, encoding="utf-8")
    print(f"[m5:report] wrote {doc_path} (results present: {sorted(results) or 'none'})", flush=True)
    return doc_path


# ---------------------------------------------------------------------------
# locked execution
# ---------------------------------------------------------------------------
def load_existing_result(out_json, cfg: ModelConfig) -> Optional[dict]:
    p = Path(out_json)
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    old_key = (doc.get("model") or {}).get("key")
    if old_key != cfg.key:
        raise ValueError(f"{p} belongs to model.key={old_key!r}, not {cfg.key!r}; use --fresh or another --out-json")
    return doc


def _lock_busy_reason(max_wait) -> str:
    return (f"heavy_eval.lock busy for > {max_wait:.0f}s at {TMP / 'heavy_eval.lock'} "
            "(Phase 1 queue running); benchmark NOT_RUN — waited politely, no second encoder started, "
            "no model downloaded")


def _run_locked(args, cfg: ModelConfig, out_json: Path, lock_wait_s: float) -> tuple[dict, dict]:
    models_dir = Path(args.models_dir)
    info = model_info_existing(cfg, models_dir)
    if info is None:
        if args.no_download:
            raise DownloadError(f"model not present at {models_dir / cfg.extract_dir} and --no-download set")
        info = download_and_extract(cfg, models_dir=models_dir,
                                    min_free_bytes=int(round(float(args.min_free_gb) * 1024 ** 3)))
    files = resolve_model_files(cfg, models_dir) or find_model_files(models_dir)
    if files is None:
        raise DownloadError(f"model files missing under {models_dir} after resolution")

    selected = parse_dataset_list(args.datasets)
    libri_items = load_libri90_audio(limit=(args.limit or None)) if "libri90" in selected else None
    tv_item = load_tv_audio() if "tv" in selected else None
    paced_spec = str(args.paced_datasets or "").strip().lower()
    paced_items = load_paced_items(args.paced_datasets, libri90_limit=args.paced_libri90_limit,
                                   limit=(args.limit or 0))
    monsoon_items, monsoon_status = load_monsoon20_audio()
    wn = None
    if ("libri90" in selected or "tv" in selected or
            ("monsoon20" in selected and monsoon_status.get("status") == "MEASURED")):
        wn = _load_exp1a().get_whisper_normalizer()

    rss0 = rss_snapshot()
    rec, load_s = build_recognizer(files, threads=int(args.threads))
    rss1 = rss_snapshot()
    so_version = getattr(_import_sherpa(), "__version__", None) or _sherpa_metadata_version()

    datasets_update: dict = {}
    if libri_items is not None:
        datasets_update["libri90"] = run_dataset_unpaced(rec, libri_items, "libri90", feed_ms=float(args.feed_ms), wn=wn)
    if tv_item is not None:
        datasets_update["tv"] = run_dataset_unpaced(rec, [tv_item], "tv", feed_ms=float(args.feed_ms), wn=wn)
    if "earnings22" in selected:
        rows_jsonl = WAVE16 / f"m5_rows_{cfg.key}_earnings22.jsonl"
        datasets_update["earnings22"] = run_earnings22_dataset(
            rec, limit=int(args.earnings_limit), feed_ms=float(args.feed_ms), rows_jsonl=str(rows_jsonl))
    if "monsoon20" in selected and monsoon_status.get("status") == "MEASURED" and monsoon_items:
        datasets_update["monsoon20"] = run_dataset_unpaced(rec, monsoon_items, "monsoon20",
                                                           feed_ms=float(args.feed_ms), wn=wn)
    elif monsoon_status.get("status") != "MEASURED":
        datasets_update["monsoon20"] = monsoon_status
    else:
        datasets_update["monsoon20"] = {
            "status": "NOT_MEASURED",
            "reason": "Monsoon20 audio present but dataset not selected in --datasets (rerun with --datasets monsoon20)",
            "path": str(TMP / "monsoon"),
        }
    latency_update = None
    if paced_items:
        protocol = "u24_paced22" if paced_spec == "u24_paced22" else "custom"
        latency_update = run_paced_dataset(rec, paced_items, dataset_label=paced_spec, feed_ms=float(args.feed_ms),
                                           rate=float(args.rate), threads=int(args.threads), protocol=protocol)
    rss2 = rss_snapshot()
    peaks = [v for v in (rss1.get("peak_rss_mb"), rss2.get("peak_rss_mb")) if v is not None]
    rss_delta = None
    if rss0.get("rss_mb") is not None and rss1.get("rss_mb") is not None:
        rss_delta = round(float(rss1["rss_mb"]) - float(rss0["rss_mb"]), 3)
    runtime = {
        "cpu": platform.processor() or platform.machine(), "machine": platform.machine(),
        "threads": int(args.threads), "sherpa_onnx_version": so_version,
        "python": platform.python_version(), "provider": "cpu",
        "clock": "time.perf_counter", "load_s": round(load_s, 6),
        "lock_wait_s": round(float(lock_wait_s), 6), "contention_flag": bool(lock_wait_s > 1.0),
        "rss_before_mb": rss0.get("rss_mb"), "rss_load_mb": rss1.get("rss_mb"),
        "rss_load_delta_mb": rss_delta, "rss_uss_load_mb": rss1.get("uss_mb"),
        "rss_after_runs_mb": rss2.get("rss_mb"),
        "rss_peak_mb": max(peaks) if peaks else None,
        "git": git_info(),
    }
    existing = None if args.fresh else load_existing_result(out_json, cfg)
    payload = config_payload(cfg, threads=int(args.threads), model_info=info)
    run_record = {"timestamp_iso": now_iso(), "datasets": sorted(datasets_update), "paced": bool(paced_items),
                  "feed_ms": float(args.feed_ms), "rate": float(args.rate), "threads": int(args.threads),
                  "lock_wait_s": round(float(lock_wait_s), 6), "load_s": round(load_s, 6), "runtime": runtime}
    merged = merge_result(existing, config_payload=payload, datasets_update=datasets_update,
                          latency_update=latency_update, runtime_update=runtime, run_record=run_record)
    merged["cleanup"] = {"promoted": bool(args.keep_model), "pending": True, "model_dir": info.get("model_dir")}
    merged["notes"] = ("sherpa-onnx OnlineRecognizer.from_transducer greedy_search; 100 ms feed blocks; "
                       "one checkpoint at a time; HeavyLock held for all inference; non-promoted dirs deleted after save")
    _write_json(out_json, merged)
    print(f"[m5] saved {out_json}", flush=True)
    return merged, info


def _get_heavy_lock_cls():
    from experiments.mtkv_proto import HeavyLock
    return HeavyLock


def run_one(args, cfg: ModelConfig) -> int:
    out_json = Path(args.out_json) if getattr(args, "out_json", "") else result_path(cfg)
    try:
        HeavyLock = _get_heavy_lock_cls()
    except Exception as e:  # noqa: BLE001
        update_status_file(cfg.key, "ERROR", f"cannot import HeavyLock: {e}")
        print(f"[m5] ERROR: cannot import HeavyLock: {e}", flush=True)
        return 1
    held = HeavyLock(max_wait_s=args.lock_max_wait, verbose=True)
    try:
        held.__enter__()
    except TimeoutError:
        reason = _lock_busy_reason(args.lock_max_wait)
        update_status_file(cfg.key, "NOT_RUN", reason)
        print(f"[m5] BLOCKED: {reason}", flush=True)
        if not args.no_report:
            generate_report()
        return 3
    lock_wait = 0.0
    try:
        lock_wait = float(held.wait_s)
        merged, info = _run_locked(args, cfg, out_json, lock_wait)
    except DiskPreflightError as e:
        reason = f"disk preflight failed: {e}"
        update_status_file(cfg.key, "NOT_RUN", reason)
        print(f"[m5] BLOCKED: {reason}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if not args.keep_model:
            try:
                remove_model_artifacts(cfg, models_dir=args.models_dir)
            except Exception:  # noqa: BLE001
                pass
        update_status_file(cfg.key, "ERROR", f"{type(e).__name__}: {e}")
        print(f"[m5] ERROR: {type(e).__name__}: {e}", flush=True)
        return 1
    finally:
        held.__exit__(None, None, None)

    # Non-promoted downloads are removed right after the JSON result was saved.
    if args.keep_model:
        cleanup = {"promoted": True, "archive_deleted": False, "model_dir_deleted": False,
                   "removed": [], "model_dir": info.get("model_dir")}
    else:
        rem = remove_model_artifacts(cfg, models_dir=args.models_dir, model_dir=info.get("model_dir"))
        archive_path = Path(args.models_dir) / cfg.archive_name
        cleanup = {"promoted": False, "archive_deleted": bool(rem.get("archive") or not archive_path.exists()),
                   "model_dir_deleted": bool(rem.get("dir")), "removed": rem.get("removed") or [],
                   "model_dir": info.get("model_dir"), "removed_at_iso": now_iso()}
    try:
        doc = load_existing_result(out_json, cfg) or merged
        doc["cleanup"] = cleanup
        _write_json(out_json, doc)
    except Exception as e:  # noqa: BLE001
        print(f"[m5] warning: cleanup status rewrite failed: {e}", flush=True)
        merged["cleanup"] = cleanup
        _write_json(out_json, merged)
    note = ("completed; result JSON saved" +
            ("; model promoted (kept on disk)" if args.keep_model else "; non-promoted model dir/archive deleted after JSON save"))
    update_status_file(cfg.key, "MEASURED", note, extra={"result_json": str(out_json), "lock_wait_s": round(lock_wait, 3)})
    print(f"[m5] {cfg.key} MEASURED -> {out_json} (cleanup: {cleanup.get('model_dir_deleted')}, promoted={args.keep_model})",
          flush=True)
    if not args.no_report:
        generate_report()
    return 0


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------
def _validate_common_args(args) -> None:
    if float(args.feed_ms) <= 0:
        raise ValueError("--feed-ms must be > 0")
    if float(args.rate) <= 0:
        raise ValueError("--rate must be > 0")
    if int(args.threads) < 1:
        raise ValueError("--threads must be >= 1")
    if int(args.limit) < 0 or int(args.earnings_limit) < 0:
        raise ValueError("--limit/--earnings-limit must be >= 0")
    if float(args.min_free_gb) < 0:
        raise ValueError("--min-free-gb must be >= 0")


def cmd_plan(args) -> int:
    cfgs = parse_model_specs(args.models)
    models_dir = Path(args.models_dir)
    print(f"[m5:plan] models_dir={models_dir}")
    env = collect_environment_status(models_dir)
    print(f"[m5:plan] env={json.dumps(env, ensure_ascii=False)}")
    for cfg in cfgs:
        mi = model_info_existing(cfg, models_dir)
        print(f"[m5:plan] {cfg.key}: bytes={cfg.archive_bytes:,} present={mi is not None} url={cfg.url}")
    if args.check_data:
        t0 = time.perf_counter()
        lib = load_libri90_audio(limit=(args.limit or None))
        print(f"[m5:plan] libri90: n={len(lib)} audio_s={sum(x['dur_s'] for x in lib):.2f} "
              f"refs_nonempty={sum(1 for x in lib if x['ref'])}")
        tv = load_tv_audio()
        print(f"[m5:plan] tv: audio_s={tv['dur_s']:.3f} ref_chars={len(tv['ref'])}")
        paced = load_paced_items(args.paced_datasets, libri90_limit=args.paced_libri90_limit, limit=(args.limit or 0))
        print(f"[m5:plan] paced[{args.paced_datasets}]: n={len(paced)} audio_s={sum(x['dur_s'] for x in paced):.2f}")
        items, status = load_monsoon20_audio()
        print(f"[m5:plan] monsoon20: {json.dumps(status, ensure_ascii=False)}")
        cache = TMP / "earnings22_aa_chunked"
        chunks_jsonl = cache / "earnings22_cleaned_aa_chunked_v1.jsonl"
        n_chunks = n_audio = 0
        if chunks_jsonl.exists():
            chunks = [json.loads(l) for l in chunks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            n_chunks = len(chunks)
            adir = cache / "audio"
            n_audio = sum(1 for c in chunks if (adir / c["file_name"]).is_file())
        print(f"[m5:plan] earnings22: chunks_manifest={n_chunks} audio_cached={n_audio} cache={cache}")
        print(f"[m5:plan] data check elapsed {time.perf_counter() - t0:.1f}s")
    print(f"[m5:plan] disk free >= {args.min_free_gb} GiB required before each download: "
          f"ok={int(env.get('disk_free_gib') is not None and env['disk_free_gib'] >= float(args.min_free_gb))}")
    return 0


def cmd_download(args) -> int:
    cfg = parse_model_spec(args.model)
    models_dir = Path(args.models_dir)
    info = model_info_existing(cfg, models_dir)
    if info is not None:
        print(f"[m5:download] already present: {info['model_dir']}", flush=True)
        return 0
    try:
        info = download_and_extract(cfg, models_dir=models_dir,
                                    min_free_bytes=int(round(float(args.min_free_gb) * 1024 ** 3)))
    except DiskPreflightError as e:
        print(f"[m5:download] BLOCKED: {e}", flush=True)
        return 4
    except Exception as e:  # noqa: BLE001
        print(f"[m5:download] ERROR: {type(e).__name__}: {e}", flush=True)
        return 1
    print(f"[m5:download] {cfg.key} extracted to {info['model_dir']} sha256={info['sha256']} "
          f"archive_deleted={info['archive_deleted_after_extract']} free_after={info['free_gib_after']} GiB", flush=True)
    return 0


def cmd_run(args) -> int:
    _validate_common_args(args)
    return run_one(args, parse_model_spec(args.model))


def cmd_run_all(args) -> int:
    _validate_common_args(args)
    if getattr(args, "out_json", ""):
        raise ValueError("--out-json is only supported with single-config `run`")
    cfgs = parse_model_specs(args.models)
    rc_all = 0
    for idx, cfg in enumerate(cfgs):
        rc = run_one(args, cfg)
        if rc != 0:
            rc_all = rc_all or rc
            if rc == 3:
                reason = ((load_status().get("configs") or {}).get(cfg.key) or {}).get("reason") or _lock_busy_reason(args.lock_max_wait)
                for rest in cfgs[idx + 1:]:
                    update_status_file(rest.key, "NOT_RUN", reason)
                if not args.no_report:
                    generate_report()
                break
            if rc == 4:
                break
    return rc_all


def cmd_report(args) -> int:
    generate_report(results_dir=args.results_dir, doc_path=args.doc, status_path=args.status_json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="exp41_sibling_stream_bench.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--threads", type=int, default=2)
    common.add_argument("--feed-ms", type=float, default=FEED_MS_DEFAULT)
    common.add_argument("--rate", type=float, default=1.0)
    common.add_argument("--paced-datasets", default="u24_paced22",
                        help="'u24_paced22' (exact 22-utt / 245.69 s U24 protocol), 'none', or comma list via exp1a loaders")
    common.add_argument("--paced-libri90-limit", type=int, default=None)
    common.add_argument("--models-dir", default=str(MODELS_DIR))
    common.add_argument("--min-free-gb", type=float, default=MIN_FREE_GIB)
    common.add_argument("--lock-max-wait", type=float, default=None)
    common.add_argument("--keep-model", action="store_true", help="promote: keep unpacked model dir + archive after JSON")
    common.add_argument("--no-download", action="store_true")
    common.add_argument("--no-report", action="store_true")
    common.add_argument("--limit", type=int, default=0, help="libri90 utterance limit (0=all)")
    common.add_argument("--earnings-limit", type=int, default=0)
    common.add_argument("--out-json", default="", help="override output JSON (single `run` only)")
    common.add_argument("--fresh", action="store_true", help="ignore any existing result JSON for this config")
    p_plan = sub.add_parser("plan", parents=[common], help="preflight/config/data check; no download, no inference")
    p_plan.add_argument("--models", default=",".join(DEFAULT_MODEL_SPECS))
    p_plan.add_argument("--check-data", action="store_true")
    p_plan.set_defaults(func=cmd_plan)
    p_dl = sub.add_parser("download", parents=[common], help="download+extract one checkpoint (>=2.5 GiB preflight)")
    p_dl.add_argument("--model", required=True)
    p_dl.set_defaults(func=cmd_download)
    p_run = sub.add_parser("run", parents=[common], help="benchmark one model/chunk config under HeavyLock")
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--datasets", default="libri90,tv,earnings22,monsoon20")
    p_run.set_defaults(func=cmd_run)
    p_all = sub.add_parser("run-all", parents=[common], help="benchmark configs sequentially (one checkpoint at a time)")
    p_all.add_argument("--models", default=",".join(DEFAULT_MODEL_SPECS))
    p_all.add_argument("--datasets", default="libri90,tv,earnings22,monsoon20")
    p_all.set_defaults(func=cmd_run_all)
    p_rep = sub.add_parser("report", help="regenerate docs/wave16_single_model/m5_benchmark.md from result JSONs")
    p_rep.add_argument("--results-dir", default=str(RESULTS_DIR))
    p_rep.add_argument("--doc", default=str(DOC_PATH))
    p_rep.add_argument("--status-json", default=str(STATUS_PATH))
    p_rep.set_defaults(func=cmd_report)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as e:
        print(f"[m5] usage error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

