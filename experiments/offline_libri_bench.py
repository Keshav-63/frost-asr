#!/usr/bin/env python3
"""Full LibriSpeech test-clean + test-other OFFLINE whole-file benchmark (Parakeet-TDT-0.6B-v2 int8).

Measures the TRUE same-model int8 offline WER ceiling on the official full
LibriSpeech test-clean (2,620 utts) + test-other (2,939 utts) splits using the
exact same frozen int8 ONNX checkpoint as Frost streaming:

  raw 16 kHz audio -> mel_frontend (utterance-normalized 128-mel)
  -> single_shot_encode (whole utterance, one graph call, no streaming caches,
     same unmodified encoder.int8.onnx + default optimized graph_opts)
  -> batch_tdt (greedy TDT, default decoder/joiner.int8.onnx, no beam)
  -> transcript (hyp).

No chunking, no streaming KV/conv caches, no collapse fallback, no final pass.
This is the same code path as StatefulParakeetSession's whole-file refinement
(`_run_whole_file_refinement`), run standalone for every utterance.

Scoring (three contracts, kept separate and explicit):
  * whisper_proxy   - vendored Whisper EnglishTextNormalizer (== open_asr_leaderboard@fc2f8dd)
                      + plain token Levenshtein (frost.wer._edit_distance), pooled/macro WER + pooled CER.
  * frost_wer       - frost.wer.normalize + token/char Levenshtein (corpus_wer / corpus_cer).
  * oasr_components - official-component primitives on each whole utterance:
                      normalizer.eval_utils._align_pair((ref, hyp, "en", False)) =
                      EnglishTextNormalizer + kaldialign.edit_distance(..., merge_compounds=True),
                      summed over utterances (= align_manifests over the pooled manifest; cross-checked).
                      NOT an official Open ASR Leaderboard column: LibriSpeech is not an OASR
                      leaderboard dataset and these are independent whole utterances, not a chunked
                      parent manifest.

Outputs:
  * resumable per-utterance JSONL checkpoints under --ckpt-dir
  * summary JSON under --out-json (and a copy at <ckpt-dir>/summary.json)
  * optional exact-parity check against archived whole-file fallback rows (--parity-utts)

The script takes the shared heavy-eval lock directory (default
%LOCALAPPDATA%/Temp/opencode/heavy_eval.lock; mkdir-atomic, 5 s poll, stale if
heartbeat older than 15 min, heartbeat refreshed every 20 s, removed on exit)
BEFORE loading the encoder, so it is always the sole heavy ORT job.

Usage:
  python -u experiments/offline_libri_bench.py --limit 4 --splits test-clean \
      --ckpt-dir .../wave15/libri_offline_smoke_ckpt --out-json .../wave15/offline_smoke.json
  python -u experiments/offline_libri_bench.py --threads 2
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "experiments" / "whisper_normalizer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from frost.stream.stateful_encoder import (  # noqa: E402
    DEFAULT_GRAPH_OPTS,
    TDTDecoder,
    batch_tdt,
    build_encoder_session,
    mel_frontend,
    resolve_model_paths,
    single_shot_encode,
)
from frost.wer import _edit_distance, normalize as frost_normalize  # noqa: E402
from experiments.full_libri_bench import (  # noqa: E402
    SPLITS,
    _decode_audio,
    _iter_parquet,
    get_whisper_normalizer,
    libri_dir,
)

SCORING_VERSION = "offline_libri_score_v1"
MODE = "offline_whole_file_single_shot"
FULL_AUDIO_H = {split: (19452.480624999997 if split == "test-clean" else 19229.4) / 3600.0
                for split, _, _ in SPLITS}

SPLIT_FILES = {s: f for s, f, _ in SPLITS}
SPLIT_FULL_N = {s: n for s, _, n in SPLITS}
EXPECTED_FIRST_ID = {"test-clean": "6930-75918-0000", "test-other": "7902-96591-0000"}
EXPECTED_LAST_ID = {"test-clean": "121-123852-0004", "test-other": "8188-269288-0057"}


def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# heavy-eval lock (mkdir atomic + heartbeat + stale break)
# ---------------------------------------------------------------------------
class HeavyEvalLock:
    """Exclusive lock directory with heartbeat; stale after `stale_s` seconds without a heartbeat."""

    def __init__(self, lock_dir: Path, owner: str, *, poll_s: float = 5.0, stale_s: float = 900.0,
                 hb_s: float = 20.0):
        self.lock_dir = Path(lock_dir)
        self.owner = owner
        self.poll_s = float(poll_s)
        self.stale_s = float(stale_s)
        self.hb_s = float(hb_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._progress = "starting"
        self._status = "init"
        self._hb_lock = threading.Lock()
        self.acquired = False

    def _heartbeat_mtime(self) -> float:
        hb = self.lock_dir / "heartbeat.txt"
        if hb.exists():
            return hb.stat().st_mtime
        return self.lock_dir.stat().st_mtime

    def _write_heartbeat(self, status: str | None = None) -> None:
        if status is not None:
            self._status = status
        now = time.time()
        payload = {
            "ts": now,
            "iso": _iso_now(),
            "pid": os.getpid(),
            "owner": self.owner,
            "status": self._status,
            "progress": self._progress,
        }
        hb = self.lock_dir / "heartbeat.txt"
        tmp = self.lock_dir / f"heartbeat.txt.tmp{os.getpid()}"
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, hb)
        except Exception:  # noqa: BLE001 - heartbeat is best effort; never crash the run for it
            pass

    def set_progress(self, progress: str, status: str | None = "running") -> None:
        self._progress = str(progress)
        if self.acquired:
            with self._hb_lock:
                self._write_heartbeat(status)

    def _loop(self) -> None:
        while not self._stop.wait(self.hb_s):
            if self.acquired:
                with self._hb_lock:
                    self._write_heartbeat()

    def acquire(self) -> "HeavyEvalLock":
        last_wait_print = 0.0
        while True:
            try:
                self.lock_dir.mkdir(parents=False, exist_ok=False)
                # we own the directory now: write owner + first heartbeat
                owner = {"pid": os.getpid(), "owner": self.owner, "started": _iso_now(), "argv": sys.argv}
                (self.lock_dir / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
                self.acquired = True
                self._write_heartbeat("acquired")
                self._thread = threading.Thread(target=self._loop, name="heavy-eval-heartbeat", daemon=True)
                self._thread.start()
                print(f"[lock] acquired {self.lock_dir} (pid={os.getpid()})", flush=True)
                return self
            except FileExistsError:
                try:
                    age = time.time() - self._heartbeat_mtime()
                except FileNotFoundError:
                    age = 0.0
                if age > self.stale_s:
                    print(f"[lock] stale lock {self.lock_dir} (no heartbeat for {age:.0f}s > {self.stale_s:.0f}s); "
                          f"breaking it", flush=True)
                    shutil.rmtree(self.lock_dir, ignore_errors=True)
                    time.sleep(0.3)
                    continue
                now = time.time()
                if now - last_wait_print >= 60.0:
                    print(f"[lock] waiting for {self.lock_dir} (age {age:.0f}s, poll {self.poll_s:.0f}s)...",
                          flush=True)
                    last_wait_print = now
                time.sleep(self.poll_s)

    def release(self) -> None:
        if not self.acquired:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        try:
            owner_path = self.lock_dir / "owner.json"
            owner = json.loads(owner_path.read_text(encoding="utf-8")) if owner_path.exists() else {}
            if int(owner.get("pid", -1)) == os.getpid():
                shutil.rmtree(self.lock_dir, ignore_errors=True)
                print(f"[lock] released {self.lock_dir}", flush=True)
            else:
                print(f"[lock] NOT removing {self.lock_dir}: owner changed to {owner}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[lock] release warning: {e}", flush=True)
        self.acquired = False


# ---------------------------------------------------------------------------
# metadata / signatures
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_info(path: Path, *, hash_it: bool = True) -> dict:
    st = path.stat()
    out = {"path": str(path), "name": path.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if hash_it:
        out["sha256"] = _sha256_file(path)
    return out


def _model_info(paths) -> dict:
    return {
        "model_dir": str(paths.model_dir),
        "encoder": _file_info(Path(paths.encoder)),
        "decoder": _file_info(Path(paths.decoder)),
        "joiner": _file_info(Path(paths.joiner)),
        "tokens": _file_info(Path(paths.tokens)),
    }


def _run_signature(models: dict, graph_opts) -> dict:
    """Identity of the offline pipeline; prevents mixing checkpoints from another model/graph/mode."""
    return {
        "mode": MODE,
        "scoring_version": SCORING_VERSION,
        "encoder_sha256": models["encoder"]["sha256"],
        "encoder_size": models["encoder"]["size"],
        "decoder_sha256": models["decoder"]["sha256"],
        "joiner_sha256": models["joiner"]["sha256"],
        "tokens_sha256": models["tokens"]["sha256"],
        "graph_opts": list(graph_opts),
        "lookahead_q": 16,
        "normalizer": "utterance (mel_frontend per-utterance mean/var over the whole file)",
        "decode": "batch_tdt greedy TDT (default)",
        "chunking": "none",
        "streaming_caches": "none",
    }


def _git_info() -> dict:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True,
                                       stderr=subprocess.DEVNULL).strip()
        porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT), text=True,
                                            stderr=subprocess.DEVNULL).splitlines()
        return {"commit": head, "dirty": bool(porcelain), "status_porcelain": porcelain}
    except Exception as e:  # noqa: BLE001
        return {"commit": None, "error": str(e)}


def _env_info() -> dict:
    info = {
        "timestamp": _iso_now(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "numpy": np.__version__,
    }
    try:
        from importlib.metadata import version as _pkg_version
        info["pyarrow"] = _pkg_version("pyarrow")
    except Exception:  # noqa: BLE001
        info["pyarrow"] = "unknown"
    for mod in ("onnxruntime", "soundfile", "kaldialign", "psutil", "onnx"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except Exception as e:  # noqa: BLE001
            info[mod] = f"unavailable: {e}"
    return info


def get_oasr_eval_utils():
    from normalizer import eval_utils as eu  # vendored open_asr_leaderboard@fc2f8dd component code

    return eu


def _mem_snapshot() -> dict:
    """Process RSS + commit (private/pagefile) + peak values, and system available physical memory."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return {
            "rss_mb": int(mi.rss // (1024 * 1024)),
            "commit_mb": int(getattr(mi, "pagefile", 0) // (1024 * 1024)),
            "peak_rss_mb": int(getattr(mi, "peak_wset", mi.rss) // (1024 * 1024)),
            "peak_commit_mb": int(getattr(mi, "peak_pagefile", 0) // (1024 * 1024)),
            "avail_phys_mb": int(psutil.virtual_memory().available // (1024 * 1024)),
        }
    except Exception:  # noqa: BLE001
        return {"rss_mb": -1, "commit_mb": -1, "peak_rss_mb": -1, "peak_commit_mb": -1, "avail_phys_mb": -1}


def _get_rss_mb():
    return _mem_snapshot()["rss_mb"]


def _peak_rss_mb():
    return _mem_snapshot()["peak_rss_mb"]


# ---------------------------------------------------------------------------
# checkpoint helpers (same pattern as full_libri_bench.py + torn-tail repair)
# ---------------------------------------------------------------------------
def _check_ckpt_signature(ckpt_dir: Path, sig: dict) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sig_path = ckpt_dir / "run_signature.json"
    if sig_path.exists():
        old = json.loads(sig_path.read_text(encoding="utf-8"))
        if old != sig:
            raise RuntimeError(
                f"checkpoint dir {ckpt_dir} belongs to a different run: {old} != {sig}. "
                "Use a fresh --ckpt-dir (and --out-json) for each model/graph/mode.")
        return
    existing = sorted(q.name for q in ckpt_dir.glob("*.jsonl") if q.stat().st_size > 0)
    if existing:
        raise RuntimeError(
            f"checkpoint dir {ckpt_dir} has existing rows {existing} but no run_signature.json; "
            "refusing to mix an unsigned/older checkpoint. Use a fresh --ckpt-dir.")
    sig_path.write_text(json.dumps(sig, indent=1), encoding="utf-8")


def _repair_ckpt_tail(path: Path) -> bool:
    """Truncate an incomplete trailing JSONL line left by a hard kill (so the next append starts clean)."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1
    with path.open("r+b") as f:
        f.truncate(cut)
    return True


def _load_ckpt(path: Path) -> dict[int, dict]:
    recs: dict[int, dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    recs[int(r["idx"])] = r
                except Exception:  # noqa: BLE001 - tolerate any malformed/truncated line
                    continue
    return recs


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _score_utterance(ref: str, hyp: str, wn, eu) -> dict:
    """Per-utterance scores under all three contracts (Whisper proxy, frost.wer, OASR components)."""
    hyp = hyp or ""
    # 1) Whisper EnglishTextNormalizer proxy: plain word/char Levenshtein (full_libri_bench contract)
    rn, hn = wn(ref), wn(hyp)
    rw, hw = rn.split(), hn.split()
    empty_ref = int(not rw)
    if rw:
        w_edits = _edit_distance(rw, hw)
        w_words = len(rw)
        w_wer = w_edits / w_words
    else:
        w_edits, w_words, w_wer = (0 if not hw else len(hw)), 0, None
    w_cer_edits = _edit_distance(list(rn), list(hn))
    w_chars = len(rn)
    w_cer = (w_cer_edits / w_chars) if w_chars else (0.0 if not hn else 1.0)
    # 2) frost.wer normalizer
    frn, fhn = frost_normalize(ref), frost_normalize(hyp)
    fr, fh = frn.split(), fhn.split()
    if fr:
        f_edits = _edit_distance(fr, fh)
        f_words = len(fr)
        f_wer = f_edits / f_words
    else:
        f_edits, f_words, f_wer = (0 if not fh else len(fh)), 0, None
    f_cer_edits = _edit_distance(list(frn), list(fhn))
    f_chars = len(frn)
    f_cer = (f_cer_edits / f_chars) if f_chars else (0.0 if not fhn else 1.0)
    # 3) official OASR components: EnglishTextNormalizer + kaldialign merge_compounds=True
    c = eu._align_pair((ref, hyp, "en", False))
    if c["ref_len"]:
        oasr_wer = c["total"] / c["ref_len"]
    else:
        oasr_wer = 0.0 if not hn else 1.0
    return {
        # Whisper proxy (legacy / full_libri_bench contract)
        "wer": w_wer, "edits": int(w_edits), "ref_words": int(w_words),
        "cer": w_cer, "cer_edits": int(w_cer_edits), "ref_chars": int(w_chars),
        # frost.wer
        "frost_wer": f_wer, "frost_edits": int(f_edits), "frost_ref_words": int(f_words),
        "frost_cer": f_cer, "frost_cer_edits": int(f_cer_edits), "frost_ref_chars": int(f_chars),
        # OASR components (word-level)
        "oasr_ins": int(c["ins"]), "oasr_del": int(c["del"]), "oasr_sub": int(c["sub"]),
        "oasr_edits": int(c["total"]), "oasr_ref_len": int(c["ref_len"]), "oasr_wer": oasr_wer,
        # flags
        "empty_hyp": int(not hn), "empty_hyp_raw": int(not hyp.strip()), "empty_ref": empty_ref,
    }


def _aggregate_metrics(rows: list[dict], eu, *, crosscheck: bool = True) -> dict:
    """Aggregate per-utterance stored scores into pooled + macro metrics under the three contracts."""
    n = len(rows)
    we = ww = ce = cc = fe = fw = fce = fc = oi = od = os_ = ot = orl = 0
    per_w: list[float] = []
    per_f: list[float] = []
    per_o: list[float] = []
    empty_hyp = empty_hyp_raw = empty_ref = 0
    for r in rows:
        we += int(r["edits"]); ww += int(r["ref_words"])
        ce += int(r["cer_edits"]); cc += int(r["ref_chars"])
        if r.get("wer") is not None:
            per_w.append(float(r["wer"]))
        fe += int(r["frost_edits"]); fw += int(r["frost_ref_words"])
        fce += int(r["frost_cer_edits"]); fc += int(r["frost_ref_chars"])
        if r.get("frost_wer") is not None:
            per_f.append(float(r["frost_wer"]))
        oi += int(r["oasr_ins"]); od += int(r["oasr_del"]); os_ += int(r["oasr_sub"])
        ot += int(r["oasr_edits"]); orl += int(r["oasr_ref_len"])
        if r.get("oasr_wer") is not None:
            per_o.append(float(r["oasr_wer"]))
        empty_hyp += int(r.get("empty_hyp", 0))
        empty_hyp_raw += int(r.get("empty_hyp_raw", 0))
        empty_ref += int(r.get("empty_ref", 0))
    whisper = {
        "pooled_wer": (we / ww) if ww else None,
        "pooled_cer": (ce / cc) if cc else None,
        "edits": int(we), "ref_words": int(ww),
        "cer_edits": int(ce), "ref_chars": int(cc),
        "macro_utt_wer": float(np.mean(per_w)) if per_w else None,
        "n_scored_utt": len(per_w), "n_utts": n,
        "empty_hyp": int(empty_hyp), "empty_hyp_raw": int(empty_hyp_raw), "empty_ref": int(empty_ref),
    }
    frost = {
        "pooled_wer": (fe / fw) if fw else None,
        "pooled_cer": (fce / fc) if fc else None,
        "edits": int(fe), "ref_words": int(fw),
        "cer_edits": int(fce), "ref_chars": int(fc),
        "macro_utt_wer": float(np.mean(per_f)) if per_f else None,
        "n_scored_utt": len(per_f), "n_utts": n,
    }
    oasr = {
        "pooled_wer": (ot / orl) if orl else None,
        "total_edits": int(ot), "ref_len": int(orl),
        "ins": int(oi), "del": int(od), "sub": int(os_),
        "edits_breakdown": f"ins={oi} del={od} sub={os_}",
        "macro_utt_wer": float(np.mean(per_o)) if per_o else None,
        "n_scored_utt": len(per_o), "n_utts": n,
    }
    if crosscheck:
        # Manifest-level cross-check of OASR components: align_manifests pools _align_pair over all pairs.
        manifest = [{"parent_id": f"u{i}", "text": r["ref"], "pred_text": r.get("hyp") or "",
                     "duration": float(r.get("audio_s") or 0.0)} for i, r in enumerate(rows)]
        cnt = eu.align_manifests([manifest], language="en", multilingual=False, num_workers=1)[0]
        ok = (int(cnt["ins"]) == oi and int(cnt["del"]) == od and int(cnt["sub"]) == os_
              and int(cnt["total"]) == ot and int(cnt["ref_len"]) == orl)
        oasr["align_manifests_crosscheck"] = {
            "match": bool(ok),
            "ins": int(cnt["ins"]), "del": int(cnt["del"]), "sub": int(cnt["sub"]),
            "total_edits": int(cnt["total"]), "ref_len": int(cnt["ref_len"]),
            "pooled_wer": (cnt["total"] / cnt["ref_len"]) if cnt["ref_len"] else None,
        }
        if not ok:
            raise RuntimeError(f"OASR components aggregate mismatch vs align_manifests: stored "
                               f"I{oi}/D{od}/S{os_}/{ot}/{orl} vs manifest {cnt}")
        # Fast word-level recheck of the Whisper-proxy sums directly from ref/hyp (guard against stale fields)
        from experiments.full_libri_bench import get_whisper_normalizer as _gwn  # local import, cached
        _wn = _gwn()
        ck_e = ck_w = ck_f_e = ck_f_w = 0
        for r in rows:
            rw = _wn(r["ref"]).split()
            hw = _wn(r.get("hyp") or "").split()
            ck_e += _edit_distance(rw, hw)
            ck_w += len(rw)
            fr = frost_normalize(r["ref"]).split()
            fh = frost_normalize(r.get("hyp") or "").split()
            ck_f_e += _edit_distance(fr, fh)
            ck_f_w += len(fr)
        whisper["recomputed_word_check"] = {"match": bool(ck_e == we and ck_w == ww), "edits": int(ck_e),
                                            "ref_words": int(ck_w)}
        frost["recomputed_word_check"] = {"match": bool(ck_f_e == fe and ck_f_w == fw), "edits": int(ck_f_e),
                                          "ref_words": int(ck_f_w)}
        if not (ck_e == we and ck_w == ww and ck_f_e == fe and ck_f_w == fw):
            raise RuntimeError("stored word-edit sums do not match ref/hyp recomputation; refusing to write summary")
    return {"whisper_proxy": whisper, "frost_wer": frost, "oasr_components": oasr}


def _arr_stats(a: np.ndarray) -> dict:
    if not a.size:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def _timing_metrics(rows: list[dict]) -> dict:
    def col(key: str) -> np.ndarray:
        return np.asarray([float(r.get(key) or 0.0) for r in rows], dtype=np.float64)

    audio, wall, enc, dec, mel = col("audio_s"), col("wall_s"), col("enc_s"), col("dec_s"), col("mel_s")
    adec = col("audio_decode_s")
    a_s, w_s, e_s, d_s, m_s, ad_s = (float(x.sum()) for x in (audio, wall, enc, dec, mel, adec))
    return {
        "n_utts": len(rows),
        "audio_s": a_s, "audio_h": a_s / 3600.0,
        "wall_s": w_s, "enc_s": e_s, "dec_s": d_s, "mel_s": m_s, "audio_decode_s": ad_s,
        "rtf": (w_s / a_s) if a_s else None,
        "rtfx": (a_s / w_s) if w_s else None,
        "enc_rtf": (e_s / a_s) if a_s else None,
        "dec_rtf": (d_s / a_s) if a_s else None,
        "mel_rtf": (m_s / a_s) if a_s else None,
        "rtf_incl_audio_decode": ((w_s + ad_s) / a_s) if a_s else None,
        "mean_utt_audio_s": (a_s / len(rows)) if rows else None,
        "per_utt_wall_s": _arr_stats(wall),
        "per_utt_enc_s": _arr_stats(enc),
        "per_utt_dec_s": _arr_stats(dec),
        "per_utt_mel_s": _arr_stats(mel),
        "per_utt_audio_s": _arr_stats(audio),
        "n_joins": int(sum(int(r.get("n_joins") or 0) for r in rows)),
        "n_words_hyp": int(sum(int(r.get("n_words") or 0) for r in rows)),
        "fallback_utts": int(sum(1 for r in rows if r.get("fallback"))),
        "text_source_counts": {MODE: len(rows)},
        "empty_hyp": int(sum(1 for r in rows if not (r.get("hyp") or "").strip())),
    }


def _verify_parquet(libri: Path, split: str) -> int:
    path = libri / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(f"missing parquet split {path}; restore full LibriSpeech test splits first")
    pf = pq.ParquetFile(path)
    n = int(pf.metadata.num_rows)
    want = SPLIT_FULL_N[split]
    if n != want:
        raise RuntimeError(f"{path} has {n} rows, expected {want} (full official LibriSpeech {split}). "
                           "Restore the full parquet split before running; refusing to run on a slice.")
    first = pf.read_row_group(0, columns=["id"]).column("id")[0].as_py()
    last = pf.read_row_group(int(pf.metadata.num_row_groups) - 1, columns=["id"]).column("id")[-1].as_py()
    if first != EXPECTED_FIRST_ID[split] or last != EXPECTED_LAST_ID[split]:
        raise RuntimeError(f"{path} id bounds ({first} .. {last}) do not match official LibriSpeech {split} "
                           f"({EXPECTED_FIRST_ID[split]} .. {EXPECTED_LAST_ID[split]}); refusing to run.")
    return n


# ---------------------------------------------------------------------------
# parity check against archived whole-file fallback rows (exact path equivalence)
# ---------------------------------------------------------------------------
def _run_parity_check(spec: str, libri: Path, sess, tdt, ckpt_dir: Path, v2_dir: Path, eu) -> list[dict]:
    wn = get_whisper_normalizer()
    out: list[dict] = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        split, idx_s = item.split(":")
        idx = int(idx_s)
        fname = SPLIT_FILES[split]
        arch = {}
        arch_path = v2_dir / f"{split}.jsonl"
        if arch_path.exists():
            with arch_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:  # noqa: BLE001
                        continue
                    if int(r.get("idx", -1)) == idx:
                        arch = r
                        break
        found = False
        for i, uid, raw_audio, ref in _iter_parquet(libri / fname, {"id"}):
            if i != idx:
                continue
            found = True
            x = _decode_audio(raw_audio)
            t0 = time.perf_counter()
            mel = mel_frontend(x)
            t1 = time.perf_counter()
            frames = single_shot_encode(sess, mel)
            t2 = time.perf_counter()
            hyp, joins = batch_tdt(tdt, frames)
            t3 = time.perf_counter()
            rec = {
                "split": split, "idx": idx, "uid": uid, "ref": ref, "offline_hyp": hyp,
                "audio_s": float(len(x)) / 16000.0, "mel_frames": int(mel.shape[1]),
                "enc_frames": int(frames.shape[0]), "n_joins": int(joins),
                "mel_s": t1 - t0, "enc_s": t2 - t1, "dec_s": t3 - t2, "wall_s": t3 - t0,
                "archived_text": arch.get("text"), "archived_text_source": arch.get("text_source"),
                "archived_split": arch.get("split"), "archived_id": arch.get("id"),
                "exact_match": (hyp == arch.get("text")) if arch else None,
                "enforced": bool(arch and arch.get("text_source") == "fallback_whole"),
                "scores": _score_utterance(ref, hyp, wn, eu),
            }
            out.append(rec)
            print(f"[parity] {split}:{idx} uid={uid} dur={rec['audio_s']:.2f}s exact={rec['exact_match']} "
                  f"(archived source={arch.get('text_source')}, enforced={rec['enforced']}) "
                  f"hyp={hyp[:90]!r}", flush=True)
            break
        if not found:
            raise RuntimeError(f"parity idx {split}:{idx} not found in {libri / fname}")
    (ckpt_dir / "parity_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    enforced = [r for r in out if r["enforced"]]
    if any(not r["exact_match"] for r in enforced):
        raise RuntimeError("parity check FAILED: offline output differs from archived whole-file fallback path: "
                           + json.dumps([{k: r[k] for k in ("split", "idx", "uid", "offline_hyp", "archived_text")}
                                         for r in enforced if not r["exact_match"]], ensure_ascii=False))
    print(f"[parity] {len(out)} utts checked, {len(enforced)} enforced whole-file fallback rows, all exact="
          f"{all(r['exact_match'] for r in enforced)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--libri-dir", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="limit utterances per split (smoke test only; 0 = full)")
    ap.add_argument("--splits", default="test-clean,test-other")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--progress-every", type=int, default=25)
    ap.add_argument("--lock-dir", default=None)
    ap.add_argument("--parity-utts", default=None,
                    help="optional comma list split:idx (e.g. test-clean:91,test-other:199) to verify exact "
                         "equality with archived whole-file fallback text before the main loop")
    ap.add_argument("--v2-ckpt-dir", default=None, help="archived full_libri_bench_run_v2 dir for --parity-utts")
    ap.add_argument("--arena", type=int, choices=[0, 1], default=1,
                    help="ORT CPU memory arena + memory pattern (1=default/on, 0=off: lower/variable-shape memory "
                         "footprint; outputs identical, affects timing only)")
    ap.add_argument("--linpos-pin", type=int, choices=[0, 1], default=0,
                    help="keep the encoder's LinPosCache pin policy (1) or disable it (0, default: only the 2-entry "
                         "tail LRU stays; outputs identical, bounds whole-file memory because the streaming pin "
                         "pattern would otherwise pin every T_new=40 mod 16 seen, up to ~1 GB)")
    ap.add_argument("--require-complete", action="store_true",
                    help="exit nonzero if any requested split does not cover all expected rows")
    args = ap.parse_args(argv)

    tmp_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Temp" / "opencode"
    libri = Path(args.libri_dir) if args.libri_dir else libri_dir()
    wave15 = tmp_root / "wave15"
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else wave15 / "libri_offline_ckpt"
    out_json = Path(args.out_json) if args.out_json else ROOT / "results" / "libri_full_offline_int8.json"
    lock_dir = Path(args.lock_dir) if args.lock_dir else tmp_root / "heavy_eval.lock"
    v2_dir = Path(args.v2_ckpt_dir) if args.v2_ckpt_dir else tmp_root / "full_libri_bench_run_v2"
    want_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = [s for s in want_splits if s not in SPLIT_FILES]
    if unknown:
        raise SystemExit(f"unknown splits {unknown}; choose from {list(SPLIT_FILES)}")

    t_prog0 = time.perf_counter()
    started_at = _iso_now()

    # --- data guard: full official splits only (never run on accidental 30-row slices) ---
    for split in want_splits:
        n_parquet = _verify_parquet(libri, split)
        print(f"[offline] data {split}: {libri / SPLIT_FILES[split]} rows={n_parquet} (expected {SPLIT_FULL_N[split]})",
              flush=True)

    # --- scoring helpers (no ORT yet) ---
    wn = get_whisper_normalizer()
    eu = get_oasr_eval_utils()

    # --- model identity + checkpoint signature ---
    paths = resolve_model_paths(args.model_dir)
    t_hash0 = time.perf_counter()
    models = _model_info(paths)
    sig = _run_signature(models, DEFAULT_GRAPH_OPTS)
    print(f"[offline] models hashed in {time.perf_counter() - t_hash0:.1f}s: dir={paths.model_dir} "
          f"encoder_sha256={models['encoder']['sha256'][:16]}... graph_opts={list(DEFAULT_GRAPH_OPTS)}", flush=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _check_ckpt_signature(ckpt_dir, sig)

    # load existing checkpoints (repair torn tail first)
    done_by_split: dict[str, dict[int, dict]] = {}
    repaired: dict[str, bool] = {}
    for split in want_splits:
        p = ckpt_dir / f"{split}.jsonl"
        repaired[split] = _repair_ckpt_tail(p)
        done_by_split[split] = _load_ckpt(p)
        if repaired[split]:
            print(f"[offline] repaired truncated trailing JSONL line in {p}", flush=True)
    resumed_counts = {s: len(done_by_split[s]) for s in want_splits}
    processed_counts = {s: 0 for s in want_splits}
    if any(resumed_counts.values()):
        print(f"[offline] resuming from {ckpt_dir}: " + ", ".join(f"{s}={resumed_counts[s]} rows" for s in want_splits),
              flush=True)
    else:
        print(f"[offline] fresh checkpoint {ckpt_dir}", flush=True)

    lock = HeavyEvalLock(lock_dir, owner="task0.2-offline-libri", poll_s=5.0, stale_s=900.0, hb_s=20.0)
    mem_stop = False
    t_load_s = None
    rss_after_load_mb = -1
    commit_after_load_mb = -1
    linpos_cache_stats = None
    parity_rows = None
    t_all0 = time.perf_counter()
    t_proc0 = None
    total_audio_done = 0.0
    total_utts_done = 0
    run_enc_s = 0.0
    run_dec_s = 0.0
    run_mel_s = 0.0

    print(f"[offline] out_json={out_json} threads={args.threads} limit={args.limit or 'full'} splits={want_splits} "
          f"mode={MODE} scoring={SCORING_VERSION}", flush=True)
    try:
        lock.acquire()
        lock.set_progress("loading models", status="loading")
        t_load0 = time.perf_counter()
        sess = build_encoder_session(paths.encoder, lookahead_q=16, threads=args.threads, arena=bool(args.arena),
                                     cache_dir=None, verbose=False, check=True, graph_opts=DEFAULT_GRAPH_OPTS)
        lpcache = getattr(sess, "_frost_linpos_cache", None)
        if lpcache is not None and not args.linpos_pin:
            # Memory safety for variable-length whole-file calls: the streaming pin policy (40, +16) would pin
            # every T_new = 40 mod 16 seen (up to ~1 GB for LibriSpeech test lengths). Only the 2-entry tail
            # LRU stays; the cached linear_pos values are bit-identical either way (outputs unchanged).
            lpcache.set_pin_policy(None, None)
        tdt = TDTDecoder(paths.model_dir, threads=args.threads, decoder=paths.decoder, joiner=paths.joiner,
                         tokens=paths.tokens)
        t_load_s = time.perf_counter() - t_load0
        mem_load = _mem_snapshot()
        rss_after_load_mb = mem_load["rss_mb"]
        commit_after_load_mb = mem_load["commit_mb"]
        print(f"[offline] model loaded in {t_load_s:.1f}s (graph_opts={list(DEFAULT_GRAPH_OPTS)}, "
              f"threads={args.threads}, arena={bool(args.arena)}, linpos_pin={bool(args.linpos_pin)}, "
              f"linpos_cache={lpcache.stats() if lpcache is not None else None}, mem={mem_load})", flush=True)

        if args.parity_utts:
            lock.set_progress("parity check", status="parity")
            parity_rows = _run_parity_check(args.parity_utts, libri, sess, tdt, ckpt_dir, v2_dir, eu)

        t_proc0 = time.perf_counter()
        for split in want_splits:
            fname = SPLIT_FILES[split]
            full_n = SPLIT_FULL_N[split]
            n_target = min(full_n, args.limit) if args.limit and args.limit > 0 else full_n
            ckpt_path = ckpt_dir / f"{split}.jsonl"
            done = done_by_split[split]
            done_audio_s = float(sum(float(r.get("audio_s", 0.0)) for r in done.values() if 0 <= int(r["idx"]) < n_target))
            # total target audio estimate for ETA (exact per-row audio for rows already in checkpoint)
            if args.limit and args.limit > 0:
                target_audio_s = None
            else:
                target_audio_s = sum(FULL_AUDIO_H[s] * 3600.0 for s in want_splits)
            print(f"[offline] {split}: {len(done)} rows in checkpoint, target {n_target}/{full_n} "
                  f"({done_audio_s / 3600.0:.2f}h done) | rss {_get_rss_mb()} MB", flush=True)
            processed_this = 0
            with ckpt_path.open("a", encoding="utf-8") as fck:
                for idx, uid, raw_audio, ref in _iter_parquet(libri / fname, {"id"}):
                    if idx >= n_target:
                        break
                    if idx in done:
                        continue
                    # ---- audio decode (outside model timings, same convention as full_libri_bench) ----
                    t_ad0 = time.perf_counter()
                    x = _decode_audio(raw_audio)
                    audio_decode_s = time.perf_counter() - t_ad0
                    audio_s = float(len(x)) / 16000.0
                    # ---- offline whole-file pipeline ----
                    t0 = time.perf_counter()
                    mel = mel_frontend(x)                     # utterance-normalized raw log-mel [128, T]
                    t1 = time.perf_counter()
                    frames = single_shot_encode(sess, mel)    # one graph call, whole utterance, no caches
                    t2 = time.perf_counter()
                    hyp, joins = batch_tdt(tdt, frames)       # greedy TDT (default decoder/joiner)
                    t3 = time.perf_counter()
                    mel_s, enc_s, dec_s, wall_s = (t1 - t0), (t2 - t1), (t3 - t2), (t3 - t0)
                    # ---- scoring (outside timed region) ----
                    sc = _score_utterance(ref, hyp, wn, eu)
                    rec = {
                        "split": split, "idx": int(idx), "uid": uid, "id": uid,
                        "ref": ref, "hyp": hyp,
                        "mode": MODE, "fallback": False,
                        "audio_s": audio_s, "audio_samples": int(len(x)),
                        "mel_frames": int(mel.shape[1]), "enc_frames": int(frames.shape[0]),
                        "n_joins": int(joins), "n_words": int(len(hyp.split())),
                        "mel_s": float(mel_s), "enc_s": float(enc_s), "dec_s": float(dec_s),
                        "wall_s": float(wall_s), "audio_decode_s": float(audio_decode_s),
                        "graph_opts": list(DEFAULT_GRAPH_OPTS),
                    }
                    rec.update(sc)
                    done[int(idx)] = rec
                    fck.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fck.flush()
                    processed_this += 1
                    processed_counts[split] += 1
                    total_audio_done += audio_s
                    total_utts_done += 1
                    run_enc_s += enc_s
                    run_dec_s += dec_s
                    run_mel_s += mel_s
                    if processed_this % 100 == 0:
                        gc.collect()
                    if processed_this % max(1, args.progress_every) == 0:
                        el = time.perf_counter() - t_proc0
                        rtf = el / total_audio_done if total_audio_done else 0.0
                        if target_audio_s is not None:
                            done_audio_total = float(sum(float(r.get("audio_s", 0.0)) for s in want_splits
                                                         for r in done_by_split[s].values()))
                            rem_audio = max(0.0, target_audio_s - done_audio_total)
                            eta_min = (rem_audio * rtf / 60.0) if rtf else 0.0
                            eta_s = f"ETA ~{eta_min:.0f}m"
                        else:
                            eta_s = "ETA n/a (limited run)"
                        ts = f"{split} {len(done)}/{n_target}"
                        lock.set_progress(ts)
                        mem = _mem_snapshot()
                        print(f"[offline] {ts} idx={idx} done={processed_this} this run | total {total_utts_done} utts "
                              f"{total_audio_done / 3600.0:.2f}h | elapsed {el / 60.0:.1f}m | "
                              f"rtf {rtf:.4f} (enc {run_enc_s / max(1e-9, total_audio_done):.4f} "
                              f"dec {run_dec_s / max(1e-9, total_audio_done):.4f}) | {eta_s} | "
                              f"rss {mem['rss_mb']} commit {mem['commit_mb']} peak_rss {mem['peak_rss_mb']} "
                              f"peak_commit {mem['peak_commit_mb']} avail_phys {mem['avail_phys_mb']} MB", flush=True)
        try:
            lpc = getattr(sess, "_frost_linpos_cache", None)
            if lpc is not None:
                linpos_cache_stats = lpc.stats()
        except Exception:  # noqa: BLE001
            pass
        print(f"[offline] processing loop finished; linpos_cache_stats={linpos_cache_stats}; mem={_mem_snapshot()}",
              flush=True)
    except MemoryError as e:  # stop cleanly; checkpoint already has every completed utterance
        mem_stop = True
        print(f"[offline] MemoryError: {e!r}. Stopping cleanly with checkpoint preserved at {ckpt_dir}; "
              f"resume with the same command.", flush=True)
        try:
            lpc = getattr(sess, "_frost_linpos_cache", None)  # type: ignore[name-defined]
            if lpc is not None:
                linpos_cache_stats = lpc.stats()
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            del sess  # type: ignore[name-defined]
        except Exception:  # noqa: BLE001
            pass
        try:
            del tdt  # type: ignore[name-defined]
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        lock.release()

    run_elapsed = time.perf_counter() - t_all0
    if mem_stop:
        return 2

    if parity_rows is not None:
        pass

    # ---------------- summary (no encoder loaded; pure CPU scoring/cross-check) ----------------
    print(f"[offline] processing done in {run_elapsed / 60.0:.1f} min (load {t_load_s:.1f}s); computing summary...",
          flush=True)
    summary: dict = {
        "benchmark": "LibriSpeech test-clean + test-other FULL - OFFLINE whole-file int8 ceiling "
                     "(Parakeet-TDT-0.6B-v2 int8 ONNX, same checkpoint as Frost streaming)",
        "mode": MODE,
        "config": {
            "model": "parakeet06b-v2 int8 ONNX (encoder.int8.onnx + decoder.int8.onnx + joiner.int8.onnx)",
            "engine": "build_encoder_session(default graph_opts, in-memory bit-exact combined graph) -> "
                      "mel_frontend (utterance norm) -> single_shot_encode -> batch_tdt (greedy TDT)",
            "graph_opts": list(DEFAULT_GRAPH_OPTS),
            "encoder_inputs_note": "single_shot_encode uses cache_len=0, empty KV past, zero conv states, "
                                   "sub_start=0, all-False mask; bit-exact with the original encoder.int8.onnx",
            "normalizer": "utterance (mel_frontend per-utterance mean/var over the whole file)",
            "decode": "greedy TDT via batch_tdt (default decoder/joiner int8, no beam)",
            "chunking": "none (whole utterance in one encoder call)",
            "streaming_caches": "none",
            "threads": int(args.threads),
            "precision": "int8 ONNX (Parakeet-TDT-0.6B-v2) + greedy TDT",
            "hardware": "Intel Core i3-1115G4 (2 cores / 4 threads), 8 GB RAM, no GPU; Windows",
            "fallback": "none (offline path has no collapse fallback / final pass)",
        },
        "scoring_contract": {
            "whisper_proxy": "vendored Whisper EnglishTextNormalizer (experiments/whisper_normalizer/normalizer == "
                             "open_asr_leaderboard@fc2f8dd) + plain token Levenshtein (frost.wer._edit_distance) per "
                             "utterance; pooled_wer = sum word edits / sum ref words; macro_utt_wer = unweighted mean "
                             "of per-utterance WER; pooled_cer = char edits / ref chars over normalizer-normalized "
                             "strings. Same contract as experiments/full_libri_bench.py.",
            "frost_wer": "frost.wer.normalize + token/char Levenshtein; pooled_wer / pooled_cer / macro_utt_wer.",
            "oasr_components": "official-component primitives on each whole utterance: vendored "
                               "normalizer.eval_utils._align_pair((ref, hyp, 'en', False)) = EnglishTextNormalizer + "
                               "kaldialign.edit_distance(tuple(ref.split()), tuple(pred.split()), merge_compounds=True). "
                               "Summed over utterances (ins/del/sub/total/ref_len) and cross-checked against "
                               "eval_utils.align_manifests([manifest], language='en', multilingual=False, num_workers=1). "
                               "NOT an official Open ASR Leaderboard column: LibriSpeech is not an OASR leaderboard "
                               "dataset and these are independent whole utterances, not a chunked parent manifest.",
            "scoring_version": SCORING_VERSION,
        },
        "max_utts_per_split": int(args.limit) if args.limit and args.limit > 0 else None,
        "splits_requested": want_splits,
        "splits": {},
        "combined": {},
        "metadata": {
            "env": _env_info(),
            "git": _git_info(),
            "models": models,
            "checkpoint_resume": {
                "checkpoint_dir": str(ckpt_dir),
                "checkpoint_files": {s: str(ckpt_dir / f"{s}.jsonl") for s in want_splits},
                "resumed_rows_at_start": resumed_counts,
                "processed_rows_this_run": processed_counts,
                "repaired_torn_tail": repaired,
                "resumed": bool(any(resumed_counts.values())),
                "resume_note": "Per-utterance JSONL checkpoints (<split>.jsonl): completed idx rows are skipped at "
                               "startup; a truncated trailing line from a hard kill is repaired before append; "
                               "run_signature.json guards model/graph/mode compatibility.",
            },
            "lock": {"dir": str(lock_dir), "stale_s": 900.0, "poll_s": 5.0, "heartbeat_s": 20.0},
            "runtime_memory_options": {
                "arena": bool(args.arena), "linpos_pin": bool(args.linpos_pin),
                "linpos_tail_lru": 2,
                "note": "Outputs are independent of these allocator/cache-reuse knobs (same session graph, weights "
                        "and single_shot_encode). arena=1 is the build_encoder_session default; arena=0 disables "
                        "the ORT CPU arena + memory pattern for variable-length calls. linpos_pin=0 disables the "
                        "streaming LinPosCache pin pattern (which would pin every T_new=40 mod 16 seen) and keeps "
                        "the 2-entry tail LRU.",
                "final_linpos_cache_stats": linpos_cache_stats,
            },
            "run": {
                "started_at": started_at,
                "finished_at": _iso_now(),
                "processing_elapsed_s": float(run_elapsed),
                "total_elapsed_s": float(time.perf_counter() - t_prog0),
                "model_load_s": float(t_load_s) if t_load_s is not None else None,
                "rss_after_load_mb": int(rss_after_load_mb),
                "commit_after_load_mb": int(commit_after_load_mb),
                "mem_snapshot_end": _mem_snapshot(),
            },
            "parity_check": parity_rows,
        },
    }

    combined_rows: list[dict] = []
    all_complete = True
    for split in want_splits:
        full_n = SPLIT_FULL_N[split]
        n_target = min(full_n, args.limit) if args.limit and args.limit > 0 else full_n
        rows = sorted(done_by_split[split].values(), key=lambda r: int(r["idx"]))
        rows = [r for r in rows if 0 <= int(r["idx"]) < n_target]
        present = {int(r["idx"]) for r in rows}
        missing = [i for i in range(n_target) if i not in present]
        complete = len(rows) == n_target
        all_complete = all_complete and complete
        if not rows:
            continue
        combined_rows.extend(rows)
        metrics = _aggregate_metrics(rows, eu, crosscheck=True)
        entry = {
            "n_rows_total_in_split": len(rows),
            "expected_n": int(n_target),
            "expected_full_n": int(full_n),
            "complete": bool(complete),
            "missing_idx_count": len(missing),
            "missing_idx_first": missing[:25],
            "timing": _timing_metrics(rows),
            **metrics,
        }
        summary["splits"][split] = entry
        wt = entry["whisper_proxy"]; st = entry["frost_wer"]; ot = entry["oasr_components"]; tm = entry["timing"]
        print(f"[offline] {split} DONE n={len(rows)}/{n_target} (complete={complete}): "
              f"Whisper proxy WER {100 * wt['pooled_wer']:.3f}% CER {100 * wt['pooled_cer']:.3f}% macro {100 * wt['macro_utt_wer']:.3f}% "
              f"({wt['edits']}/{wt['ref_words']}) | frost WER {100 * st['pooled_wer']:.3f}% CER {100 * st['pooled_cer']:.3f}% | "
              f"OASR-comp WER {100 * ot['pooled_wer']:.3f}% ({ot['total_edits']}/{ot['ref_len']} I{ot['ins']}/D{ot['del']}/S{ot['sub']}) | "
              f"wall {tm['wall_s'] / 60.0:.1f}m audio {tm['audio_h']:.3f}h RTF {tm['rtf']:.4f} "
              f"(enc {tm['enc_rtf']:.4f} dec {tm['dec_rtf']:.4f}) empty_hyp {wt['empty_hyp']}", flush=True)

    if combined_rows:
        combined_rows.sort(key=lambda r: (want_splits.index(r["split"]), int(r["idx"])))
        cmetrics = _aggregate_metrics(combined_rows, eu, crosscheck=True)
        summary["combined"] = {
            "n_rows_total": len(combined_rows),
            "expected_n": int(sum(min(SPLIT_FULL_N[s], args.limit) if args.limit and args.limit > 0 else SPLIT_FULL_N[s]
                                  for s in want_splits)),
            "expected_full_n": int(sum(SPLIT_FULL_N[s] for s in want_splits)),
            "complete": bool(all_complete),
            "timing": _timing_metrics(combined_rows),
            **cmetrics,
        }
        wt = summary["combined"]["whisper_proxy"]; st = summary["combined"]["frost_wer"]
        ot = summary["combined"]["oasr_components"]; tm = summary["combined"]["timing"]
        print(f"[offline] COMBINED n={len(combined_rows)}: Whisper proxy WER {100 * wt['pooled_wer']:.4f}% "
              f"CER {100 * wt['pooled_cer']:.4f}% macro {100 * wt['macro_utt_wer']:.4f}% ({wt['edits']}/{wt['ref_words']}) | "
              f"frost WER {100 * st['pooled_wer']:.4f}% CER {100 * st['pooled_cer']:.4f}% | "
              f"OASR-comp WER {100 * ot['pooled_wer']:.4f}% ({ot['total_edits']}/{ot['ref_len']} "
              f"I{ot['ins']}/D{ot['del']}/S{ot['sub']}) | wall {tm['wall_s'] / 60.0:.1f}m audio {tm['audio_h']:.3f}h "
              f"RTF {tm['rtf']:.4f} (enc {tm['enc_rtf']:.4f} dec {tm['dec_rtf']:.4f}) empty_hyp {wt['empty_hyp']}", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out_json)
    ckpt_copy = ckpt_dir / "summary.json"
    tmp2 = ckpt_copy.with_suffix(ckpt_copy.suffix + ".tmp")
    tmp2.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp2, ckpt_copy)
    print(f"[offline] wrote {out_json} and {ckpt_copy} (total {(time.perf_counter() - t_prog0) / 60.0:.1f} min)", flush=True)

    if args.require_complete and not all_complete:
        print("[offline] ERROR: --require-complete set but not all requested rows are present", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
