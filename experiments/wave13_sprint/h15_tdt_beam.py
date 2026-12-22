#!/usr/bin/env python3
"""Wave-13 H15: corrected frame-synchronous TDT prefix beam + free TDT-SAFE logging.

Adapted from wave12/tdt_beam_eval.py.  Runs only the frozen TDT decoder + joiner
ORT sessions on stored encoder frames (no encoder / 0.6B model, threads=1).

Stages write JSON parts under ./parts/; `--run report` merges them into
h15_tdt_beam.json and writes h15_tdt_beam.md.

Modes
-----
semimarkov : coherent semi-Markov TDT model (07 section 3.1).
             Independent log-softmax on vocab[0:1025] and duration[1025:1030].
             Blank: skip1 = logaddexp(ld[0],ld[1]) (d=0,1 folded), skip d=2..4 = ld[d].
             Non-blank y (top-k with lv[y] > log(tau)): d=0 -> same-frame r+1
             (r<4), or r=4 cap -> t+1,r=0; d=1..4 -> t+d,r=0.
             All transitions reaching the same (frame, prefix, r) are merged by
             logsumexp.  Prune each frame's r-level to B by raw score.
argmaxd    : greedy-consistent debug anchor.  At each state d*=argmax(ld) and
             the greedy guards are applied; top-k tokens are searched, the
             transition is stored/scored as one path (logsumexp merge on arrival).
             B=1, top-1, tau=0 reproduces greedy exactly.

Final selection: raw log-score is the pre-registered primary rule.  S/|Y|^alpha
and S+beta*|Y| are reported as diagnostics only (never used for pruning).  An
optional greedy anchor compares the raw-best finished prefix with the greedy
prefix under the same scorer and returns greedy if beam does not beat it; both
pure raw and anchored results are reported.  No empty guard hacks.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# paths / runtime
# ----------------------------------------------------------------------------

def _opencode_temp() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Temp" / "opencode"


DEFAULT_REPO = os.environ.get("FROST_REPO", r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = _opencode_temp()
WORK = Path(__file__).resolve().parent
PARTS = WORK / "parts"
LIBRI_NPZ = TMP / "wave11_tiny" / "stream_U24_libri90.npz"
LIBRI_META = TMP / "wave9_wavefront" / "meta_libri90.json"
WHOLE_NPZ = TMP / "wave11_tiny" / "whole_frames_eval.npz"
LONG_META = TMP / "wave9_wavefront" / "meta_long27.json"
W12_BEAM_JSON = TMP / "wave12" / "beam_b4_libri90.json"

H_THRESH = 0.55
FRONTIER_PRIMARY = "chunk16"   # last 25% of each 16-frame (1.28 s) U24 local chunk: t % 16 >= 12
FRONTIER_ALT = "look40"        # last 25% of 40-frame (3.2 s) lookahead window: t % 40 >= 30
RULES = [
    ("raw", "alpha", 0.0),
    ("alpha_0.6", "alpha", 0.6),
    ("alpha_0.8", "alpha", 0.8),
    ("alpha_1.0", "alpha", 1.0),
    ("beta_0.1", "beta", 0.1),
    ("beta_0.2", "beta", 0.2),
    ("beta_0.4", "beta", 0.4),
]


def _make_fallback_metrics(edit_distance, corpus_wer, corpus_cer):
    def _metrics(rows, text_field, whisper_norm):
        n = len(rows)
        out = {"n_utts": n}
        tot_wer_edits = tot_words = 0
        tot_cer_edits = tot_chars = 0
        per_utt_wer = []
        empty_hyp = empty_ref = 0
        for r in rows:
            ref = whisper_norm(r["ref"])
            hyp = whisper_norm(r.get(text_field) or "")
            rt, ht = ref.split(), hyp.split()
            if not rt:
                empty_ref += 1
                e = 0 if not ht else len(ht)
                w = 0
            else:
                e = edit_distance(rt, ht)
                w = len(rt)
                per_utt_wer.append(e / w)
            tot_wer_edits += e
            tot_words += w
            if not hyp:
                empty_hyp += 1
            rc, hc = list(ref), list(hyp)
            ce = edit_distance(rc, hc)
            tot_cer_edits += ce
            tot_chars += len(rc)
        out["whisper_wer"] = {
            "pooled_wer": (tot_wer_edits / tot_words) if tot_words else None,
            "pooled_cer": (tot_cer_edits / tot_chars) if tot_chars else None,
            "edits": tot_wer_edits,
            "ref_words": tot_words,
            "macro_utt_wer": float(np.mean(per_utt_wer)) if per_utt_wer else None,
            "empty_hyp": empty_hyp,
            "empty_ref": empty_ref,
        }
        refs = [r["ref"] for r in rows]
        hyps = [r.get(text_field) or "" for r in rows]
        out["frost"] = {"corpus_wer": corpus_wer(refs, hyps), "corpus_cer": corpus_cer(refs, hyps)}
        return out
    return _metrics


def _load_runtime(repo: Path) -> dict:
    if not repo.is_dir():
        raise FileNotFoundError(f"repo directory not found: {repo}")
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from frost.stream.stateful_encoder import (
        TDTDecoder, batch_tdt, ENC_DIM, VOCAB, BLANK_ID, N_DUR, FRAME_S, MAX_TOKENS_PER_FRAME,
    )
    from frost.wer import corpus_wer, corpus_cer, _edit_distance, normalize as frost_normalize

    whisper_norm = None
    metrics_fn = None
    try:
        from experiments.full_libri_bench import get_whisper_normalizer, _metrics as flb_metrics
        whisper_norm = get_whisper_normalizer()
        metrics_fn = flb_metrics
    except Exception as exc1:
        try:
            norm_root = repo / "experiments" / "whisper_normalizer"
            if norm_root.exists() and str(norm_root) not in sys.path:
                sys.path.insert(0, str(norm_root))
            from normalizer.normalizer import EnglishTextNormalizer
            whisper_norm = EnglishTextNormalizer()
            metrics_fn = _make_fallback_metrics(_edit_distance, corpus_wer, corpus_cer)
            print(f"[warn] full_libri_bench import failed ({exc1!r}); using fallback metrics", file=sys.stderr, flush=True)
        except Exception as exc2:
            raise RuntimeError(f"could not load Whisper normalizer: {exc1!r}; {exc2!r}") from exc2
    return {
        "TDTDecoder": TDTDecoder, "batch_tdt": batch_tdt, "ENC_DIM": int(ENC_DIM),
        "VOCAB": int(VOCAB), "BLANK_ID": int(BLANK_ID), "N_DUR": int(N_DUR), "FRAME_S": float(FRAME_S),
        "MAX_TOK": int(MAX_TOKENS_PER_FRAME),
        "corpus_wer": corpus_wer, "corpus_cer": corpus_cer, "edit_distance": _edit_distance,
        "frost_normalize": frost_normalize, "whisper_norm": whisper_norm, "metrics_fn": metrics_fn,
    }


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def _lae(a: float, b: float) -> float:
    """log(exp(a)+exp(b)) for a,b finite (or -inf)."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    diff = b - a
    if diff < -40.0:
        return a
    return a + math.log1p(math.exp(diff))


def _lse_vec(z: np.ndarray) -> float:
    m = float(np.max(z))
    return m + math.log(float(np.exp(z - m).sum()))


def _init_states() -> list[np.ndarray]:
    return [np.zeros((2, 1, 640), dtype=np.float32), np.zeros((2, 1, 640), dtype=np.float32)]


def _enc_frame(frames: np.ndarray, t: int, enc_dim: int) -> np.ndarray:
    return np.ascontiguousarray(frames[t].reshape(1, enc_dim, 1), dtype=np.float32)


def _dur_logp(logits_d: np.ndarray) -> np.ndarray:
    zd = np.asarray(logits_d, dtype=np.float64)
    m = float(np.max(zd))
    lse = m + math.log(float(np.exp(zd - m).sum()))
    return zd - lse


def _dur_stats(ld: np.ndarray, n_dur: int) -> dict:
    p = np.exp(ld)
    ds = np.arange(n_dur, dtype=np.float64)
    H = float(-(p * ld).sum())
    Hn = H / math.log(n_dur) if n_dur > 1 else 0.0
    E = float((p * ds).sum())
    var = float((p * (ds - E) ** 2).sum())
    sigma = math.sqrt(max(var, 0.0))
    d_arg = int(np.argmax(ld))
    dsafe = max(1, min(n_dur - 1, int(math.floor(E - 0.5 * sigma))))
    return {
        "p": [float(x) for x in p], "H": H, "Hn": Hn, "E": E,
        "sd": sigma, "d_argmax": d_arg, "dsafe": dsafe,
    }


def _frontier(t: int, mode: str) -> bool:
    if mode == "chunk16":
        return (t % 16) >= 12
    if mode == "look40":
        return (t % 40) >= 30
    if mode == "none":
        return True
    raise ValueError(f"unknown frontier mode {mode!r}")


# ----------------------------------------------------------------------------
# exact greedy (with optional TDT-SAFE logging / forced-d_safe override)
# ----------------------------------------------------------------------------

def greedy_decode(tdt, frames: np.ndarray, *, enc_dim: int, collect_safe: bool = False,
                  override_safe: bool = False, h_thresh: float = H_THRESH,
                  frontier_mode: str = FRONTIER_PRIMARY) -> dict:
    V, BLANK, N_DUR, MAX_TOK = int(tdt.VOCAB), int(tdt.BLANK), int(tdt.N_DUR), int(tdt.MAX_TOK)
    T = int(frames.shape[0])
    dec_out, states = tdt.run_dec(BLANK, _init_states())
    decoder_calls = 1
    token_ids: list[int] = []
    token_frames: list[int] = []
    pieces: list[str] = []
    joins = 0
    tf = 0
    t = 0
    score_ind = 0.0
    score_semi = 0.0
    join_log: list[dict] = []
    triggers = 0
    overrides_changed = 0
    while t < T:
        logits = tdt.join(_enc_frame(frames, t, enc_dim), dec_out)
        joins += 1
        if logits.size != V + N_DUR:
            raise ValueError(f"joiner returned {logits.size} logits, expected {V + N_DUR}")
        y = int(np.argmax(logits[:V]))
        d_arg = int(np.argmax(logits[V:V + N_DUR]))
        ld = None
        d_used = d_arg
        if collect_safe or override_safe:
            ld = _dur_logp(logits[V:V + N_DUR])
            st = _dur_stats(ld, N_DUR)
            trig = bool(_frontier(t, frontier_mode) and st["Hn"] > h_thresh)
            if override_safe and trig:
                d_used = int(st["dsafe"])
                if d_used != d_arg:
                    overrides_changed += 1
            if override_safe and trig:
                triggers += 1
            score_ind += float(logits[y] - _lse_vec(logits[:V])) + float(ld[d_arg])
            if y == BLANK:
                if d_arg <= 1 and N_DUR >= 2:
                    score_semi += float(logits[BLANK] - _lse_vec(logits[:V])) + _lae(float(ld[0]), float(ld[1]))
                else:
                    score_semi += float(logits[BLANK] - _lse_vec(logits[:V])) + float(ld[d_arg])
            else:
                score_semi += float(logits[y] - _lse_vec(logits[:V])) + float(ld[d_arg])
            if collect_safe:
                lse_v = _lse_vec(logits[:V])
                lse_d = _lse_vec(logits[V:V + N_DUR])
                lse_all = _lse_vec(logits)
                f16 = _frontier(t, "chunk16")
                f40 = _frontier(t, "look40")
                hi = st["Hn"] > h_thresh
                join_log.append({
                    "j": joins - 1, "t": int(t), "y": int(y), "d": int(d_arg),
                    "pd": [round(x, 6) for x in st["p"]],
                    "Hn": round(st["Hn"], 6), "E": round(st["E"], 6), "sd": round(st["sd"], 6),
                    "ds": int(st["dsafe"]),
                    "f16": bool(f16), "f40": bool(f40),
                    "tr16": bool(f16 and hi), "tr40": bool(f40 and hi),
                    "hi": bool(hi),
                    "ch16": bool(f16 and hi and st["dsafe"] != d_arg),
                    "ch40": bool(f40 and hi and st["dsafe"] != d_arg),
                    "jd": round(float(lse_all - (lse_v + lse_d)), 6),
                })
        else:
            # independent-log-softmax path scores only needed by beam anchor; cheap approximation
            # via logits (numpy softmax) is avoided when not requested to keep baseline exact/minimal.
            pass
        if y != BLANK:
            token_ids.append(y)
            token_frames.append(t)
            pieces.append(tdt.tokens[y])
            dec_out, states = tdt.run_dec(y, states)
            decoder_calls += 1
            tf += 1
        d = d_used
        if d > 0:
            tf = 0
        if tf >= MAX_TOK:
            tf = 0
            d = 1
        if y == BLANK and d == 0:
            tf = 0
            d = 1
        t += d
    res = {
        "text": tdt.pieces_to_text(pieces),
        "token_ids": token_ids,
        "token_frames": token_frames,
        "pieces": pieces,
        "n_tokens": len(token_ids),
        "joins": joins,
        "decoder_calls": decoder_calls,
        "triggers": triggers,
        "overrides_changed": overrides_changed,
        "join_log": join_log,
    }
    if collect_safe or override_safe:
        res["score_independent"] = float(score_ind)
        res["score_semimarkov_path"] = float(score_semi)
    return res


def greedy_scores_only(tdt, frames: np.ndarray, *, enc_dim: int) -> tuple[float, float]:
    """Fast greedy pass returning (independent path score, semimarkov path score)."""
    V, BLANK, N_DUR, MAX_TOK = int(tdt.VOCAB), int(tdt.BLANK), int(tdt.N_DUR), int(tdt.MAX_TOK)
    T = int(frames.shape[0])
    dec_out, states = tdt.run_dec(BLANK, _init_states())
    tf = 0
    t = 0
    score_ind = 0.0
    score_semi = 0.0
    while t < T:
        logits = tdt.join(_enc_frame(frames, t, enc_dim), dec_out)
        zv = np.asarray(logits[:V], dtype=np.float64)
        lse_v = _lse_vec(zv)
        zd = np.asarray(logits[V:V + N_DUR], dtype=np.float64)
        ld = _dur_logp(zd)
        y = int(np.argmax(zv))
        d_arg = int(np.argmax(zd))
        lv_y = float(zv[y] - lse_v)
        lv_b = float(zv[BLANK] - lse_v)
        score_ind += lv_y + float(ld[d_arg])
        if y == BLANK and d_arg <= 1 and N_DUR >= 2:
            score_semi += lv_b + _lae(float(ld[0]), float(ld[1]))
        else:
            score_semi += lv_y + float(ld[d_arg])
        if y != BLANK:
            dec_out, states = tdt.run_dec(y, states)
            tf += 1
        d = d_arg
        if d > 0:
            tf = 0
        if tf >= MAX_TOK:
            tf = 0
            d = 1
        if y == BLANK and d == 0:
            tf = 0
            d = 1
        t += d
    return float(score_ind), float(score_semi)


def verify_greedy_sanity(tdt, frames, g, key, batch_tdt_fn) -> dict:
    t0 = time.perf_counter()
    ref_text, ref_joins, ref_trace = batch_tdt_fn(tdt, frames, return_trace=True)
    elapsed = time.perf_counter() - t0
    errs = []
    if g["text"] != ref_text:
        errs.append(f"text greedy={g['text']!r} batch_tdt={ref_text!r}")
    if g["joins"] != int(ref_joins):
        errs.append(f"joins greedy={g['joins']} batch_tdt={ref_joins}")
    if g["n_tokens"] != len(ref_trace):
        errs.append(f"token_count greedy={g['n_tokens']} batch_tdt={len(ref_trace)}")
    if g["token_ids"] != [int(r["token"]) for r in ref_trace]:
        errs.append("token_ids differ")
    if g["token_frames"] != [int(r["frame"]) for r in ref_trace]:
        errs.append("token_frames differ")
    if errs:
        raise RuntimeError(f"greedy sanity mismatch for {key}: " + "; ".join(errs))
    return {"elapsed_s": elapsed, "ref_joins": int(ref_joins), "ref_n_tokens": len(ref_trace)}


# ----------------------------------------------------------------------------
# corrected frame-synchronous TDT beam
# ----------------------------------------------------------------------------

class _Node:
    __slots__ = ("parent", "token", "depth", "dec_out", "h", "c", "children")

    def __init__(self, parent, token, depth, dec_out, h, c):
        self.parent = parent
        self.token = token
        self.depth = depth
        self.dec_out = dec_out
        self.h = h
        self.c = c
        self.children: dict[int, int] = {}


def beam_decode(tdt, frames: np.ndarray, *, enc_dim: int, beam: int = 4, topk: int = 2,
                tau_v: float = 1e-3, mode: str = "semimarkov",
                greedy_tokens: list[int] | None = None, greedy_text: str | None = None,
                greedy_score_same_scorer: float | None = None,
                rules: list[tuple] = RULES) -> dict:
    V, BLANK, N_DUR, MAX_TOK = int(tdt.VOCAB), int(tdt.BLANK), int(tdt.N_DUR), int(tdt.MAX_TOK)
    T = int(frames.shape[0])
    B = int(beam)
    k_tok = max(1, min(int(topk), BLANK))  # non-blank ids are 0..BLANK-1
    log_tau = math.log(tau_v) if tau_v and tau_v > 0 else -math.inf
    stats = {
        "joiner_calls": 0, "joiner_cache_hits": 0, "predictor_calls": 1,
        "beam_expansions": 0, "finished_candidates": 0, "nodes_created": 1,
    }
    dec_out0, states0 = tdt.run_dec(BLANK, _init_states())
    nodes: list[_Node] = [_Node(-1, -1, 0, dec_out0, states0[0], states0[1])]
    if T == 0:
        return {
            "text": "", "token_ids": [], "score": 0.0, "n_tokens": 0,
            "finished_hypotheses": 1, "raw_best_was_empty": True, "empty_finished": True,
            "stats": stats, "rules": {}, "anchored": {
                "tokens": [], "text": "", "score": 0.0, "used_greedy": False, "reason": "T==0"},
        }

    buckets: list[dict] = [dict() for _ in range(T)]
    buckets[0][0] = 0.0  # root prefix (), r=0
    finished: dict[int, float] = {}

    def prefix_of(node_id: int) -> list[int]:
        n = nodes[node_id]
        out = [0] * n.depth
        cur = node_id
        for i in range(n.depth - 1, -1, -1):
            nd = nodes[cur]
            out[i] = nd.token
            cur = nd.parent
        return out

    def child_of(node_id: int, y: int) -> int:
        nd = nodes[node_id]
        ch = nd.children.get(y)
        if ch is not None:
            return ch
        dec_out2, states2 = tdt.run_dec(y, [nd.h, nd.c])
        child = _Node(node_id, y, nd.depth + 1, dec_out2, states2[0], states2[1])
        ch = len(nodes)
        nodes.append(child)
        nd.children[y] = ch
        stats["predictor_calls"] += 1
        stats["nodes_created"] += 1
        return ch

    lae = _lae
    for t in range(T):
        level = buckets[t]
        if not level:
            continue
        buckets[t] = None
        jcache: dict[int, tuple] = {}
        ef = None
        for r in range(MAX_TOK):
            if not level:
                break
            if len(level) > B:
                cur = sorted(level.items(), key=lambda kv: (-kv[1], kv[0]))[:B]
            else:
                cur = list(level.items())
            next_level: dict[int, float] = {}
            for node_id, score in cur:
                stats["beam_expansions"] += 1
                hit = jcache.get(node_id)
                if hit is None:
                    if ef is None:
                        ef = _enc_frame(frames, t, enc_dim)
                    logits = tdt.join(ef, nodes[node_id].dec_out)
                    stats["joiner_calls"] += 1
                    zv = np.asarray(logits[:V], dtype=np.float64)
                    lse_v = _lse_vec(zv)
                    lv_blank = float(zv[BLANK] - lse_v)
                    nbz = zv[:BLANK]  # non-blank raw logits
                    if k_tok == 1:
                        cy = [int(np.argmax(nbz))]
                    else:
                        part = np.argpartition(nbz, -k_tok)[-k_tok:]
                        cy = part[np.argsort(-nbz[part], kind="stable")]
                        cy = [int(x) for x in cy]
                    cands = []
                    for yy in cy:
                        lv_y = float(nbz[yy] - lse_v)
                        if lv_y > log_tau:
                            cands.append((yy, lv_y))
                    ld = _dur_logp(logits[V:V + N_DUR])
                    if mode == "argmaxd":
                        dstar = int(np.argmax(ld))
                        hit = (lv_blank, ld, cands, dstar)
                    else:
                        hit = (lv_blank, ld, cands, None)
                    jcache[node_id] = hit
                else:
                    stats["joiner_cache_hits"] += 1
                lv_blank, ld, cands, dstar = hit

                if mode == "argmaxd":
                    # blank: d*=0 -> skip1 scored ld[0]; d*>0 -> skip d*
                    sb = score + lv_blank
                    if dstar == 0:
                        sb1 = sb + float(ld[0])
                        if t + 1 >= T:
                            old = finished.get(node_id)
                            finished[node_id] = sb1 if old is None else lae(old, sb1)
                            stats["finished_candidates"] += 1
                        else:
                            b = buckets[t + 1]
                            old = b.get(node_id)
                            b[node_id] = sb1 if old is None else lae(old, sb1)
                    else:
                        sb1 = sb + float(ld[dstar])
                        t2 = t + dstar
                        if t2 >= T:
                            old = finished.get(node_id)
                            finished[node_id] = sb1 if old is None else lae(old, sb1)
                            stats["finished_candidates"] += 1
                        else:
                            b = buckets[t2]
                            old = b.get(node_id)
                            b[node_id] = sb1 if old is None else lae(old, sb1)
                    # non-blank tokens
                    for y, lv_y in cands:
                        ch = child_of(node_id, y)
                        base = score + lv_y
                        if dstar == 0:
                            if r < MAX_TOK - 1:
                                s2 = base + float(ld[0])
                                old = next_level.get(ch)
                                next_level[ch] = s2 if old is None else lae(old, s2)
                            else:
                                s2 = base + float(ld[0])
                                t2 = t + 1
                                if t2 >= T:
                                    old = finished.get(ch)
                                    finished[ch] = s2 if old is None else lae(old, s2)
                                    stats["finished_candidates"] += 1
                                else:
                                    b = buckets[t2]
                                    old = b.get(ch)
                                    b[ch] = s2 if old is None else lae(old, s2)
                        else:
                            s2 = base + float(ld[dstar])
                            t2 = t + dstar
                            if t2 >= T:
                                old = finished.get(ch)
                                finished[ch] = s2 if old is None else lae(old, s2)
                                stats["finished_candidates"] += 1
                            else:
                                b = buckets[t2]
                                old = b.get(ch)
                                b[ch] = s2 if old is None else lae(old, s2)
                else:
                    # ---------------- coherent semi-Markov ----------------
                    # blank edges: skip1 merges d=0,1; skip d>=2 uses ld[d]
                    sb = score + lv_blank
                    if N_DUR == 1:
                        blank_edges = ((1, float(ld[0])),)
                    else:
                        blank_edges = [(1, lae(float(ld[0]), float(ld[1])))]
                        for dd in range(2, N_DUR):
                            blank_edges.append((dd, float(ld[dd])))
                    for sk, lp in blank_edges:
                        s2 = sb + lp
                        t2 = t + sk
                        if t2 >= T:
                            old = finished.get(node_id)
                            finished[node_id] = s2 if old is None else lae(old, s2)
                            stats["finished_candidates"] += 1
                        else:
                            b = buckets[t2]
                            old = b.get(node_id)
                            b[node_id] = s2 if old is None else lae(old, s2)
                    # non-blank tokens x all durations
                    ld0 = float(ld[0]) if N_DUR > 0 else 0.0
                    for y, lv_y in cands:
                        ch = child_of(node_id, y)
                        base = score + lv_y
                        # d=0: same frame r+1 (or forced advance at cap r=4)
                        s0 = base + ld0
                        if r < MAX_TOK - 1:
                            old = next_level.get(ch)
                            next_level[ch] = s0 if old is None else lae(old, s0)
                        else:
                            t2 = t + 1
                            if t2 >= T:
                                old = finished.get(ch)
                                finished[ch] = s0 if old is None else lae(old, s0)
                                stats["finished_candidates"] += 1
                            else:
                                b = buckets[t2]
                                old = b.get(ch)
                                b[ch] = s0 if old is None else lae(old, s0)
                        # d=1..N_DUR-1 -> t+d, r=0 (d=1 at r=4 merges with d=0 in t+1)
                        for dd in range(1, N_DUR):
                            s2 = base + float(ld[dd])
                            t2 = t + dd
                            if t2 >= T:
                                old = finished.get(ch)
                                finished[ch] = s2 if old is None else lae(old, s2)
                                stats["finished_candidates"] += 1
                            else:
                                b = buckets[t2]
                                old = b.get(ch)
                                b[ch] = s2 if old is None else lae(old, s2)
            level = next_level

    if not finished:
        raise RuntimeError("beam search produced no terminal hypothesis")

    # ---- final-only selection (length handling diagnostics) ----
    fin_items = list(finished.items())
    rule_out = {}
    for name, kind, param in rules:
        best_id = None
        best_key = None
        best_score = None
        for nid, S in fin_items:
            n = nodes[nid].depth
            if kind == "alpha":
                sc = S / (max(1, n) ** float(param)) if param != 0.0 else S
            elif kind == "beta":
                sc = S + float(param) * n
            else:
                raise ValueError(kind)
            key = (-sc, -S, -n, nid)
            if best_key is None or key < best_key:
                best_key = key
                best_id = nid
                best_score = sc
        toks = prefix_of(best_id)
        rule_out[name] = {
            "tokens": toks, "text": tdt.pieces_to_text([tdt.tokens[x] for x in toks]),
            "score": float(best_score), "raw_score": float(finished[best_id]), "n_tokens": len(toks),
            "node_id": int(best_id),
        }

    raw = rule_out["raw"]
    raw_best_empty = raw["n_tokens"] == 0

    # greedy-anchor check under the same scorer
    greedy_finished_score = None
    if greedy_tokens is not None:
        cur = 0
        ok = True
        for y in greedy_tokens:
            ch = nodes[cur].children.get(int(y))
            if ch is None:
                ok = False
                break
            cur = ch
        if ok and cur in finished:
            greedy_finished_score = float(finished[cur])
    if greedy_score_same_scorer is not None:
        anchor_score = greedy_finished_score if greedy_finished_score is not None else float(greedy_score_same_scorer)
        anchor_source = "finished_logsumexp" if greedy_finished_score is not None else "greedy_path_score"
    else:
        anchor_score = greedy_finished_score
        anchor_source = "finished_logsumexp" if greedy_finished_score is not None else "none"
    g_toks = list(greedy_tokens) if greedy_tokens is not None else []
    g_text = greedy_text if greedy_text is not None else tdt.pieces_to_text([tdt.tokens[x] for x in g_toks])
    if anchor_score is None:
        anchored = {"tokens": raw["tokens"], "text": raw["text"], "score": raw["score"],
                    "used_greedy": False, "reason": "no_greedy_anchor"}
    elif raw["tokens"] == g_toks:
        anchored = {"tokens": raw["tokens"], "text": raw["text"], "score": raw["score"],
                    "used_greedy": False, "reason": "beam_equals_greedy"}
    elif raw["raw_score"] > anchor_score + 1e-12:
        anchored = {"tokens": raw["tokens"], "text": raw["text"], "score": raw["score"],
                    "used_greedy": False, "reason": "beam_raw_beats_greedy"}
    else:
        anchored = {"tokens": g_toks, "text": g_text, "score": float(anchor_score),
                    "used_greedy": True, "reason": "greedy_anchor"}
    stats["finished_hypotheses"] = len(finished)
    return {
        "text": raw["text"], "token_ids": raw["tokens"], "score": raw["score"],
        "n_tokens": raw["n_tokens"], "rank_score": raw["score"],
        "finished_hypotheses": len(finished), "finished_candidates": stats["finished_candidates"],
        "stats": stats, "raw_best_was_empty": bool(raw_best_empty),
        "empty_finished": bool(0 in finished),
        "rules": {k: {kk: vv for kk, vv in v.items() if kk != "node_id"} for k, v in rule_out.items()},
        "anchored": anchored,
        "greedy_anchor_score": (float(anchor_score) if anchor_score is not None else None),
        "greedy_anchor_source": anchor_source,
        "greedy_finished_score": greedy_finished_score,
        "nodes_created": stats["nodes_created"],
    }


# ----------------------------------------------------------------------------
# metrics / diagnostics
# ----------------------------------------------------------------------------

def word_edits(whisper_norm, ed, ref_text: str, hyp_text: str):
    r = whisper_norm(ref_text or "").split()
    h = whisper_norm(hyp_text or "").split()
    return int(ed(r, h)), len(r)


def edit_ops(whisper_norm, ref_text: str, hyp_text: str) -> dict:
    """Levenshtein ops (sub/ins/del) after Whisper normalization."""
    a = whisper_norm(ref_text or "").split()
    b = whisper_norm(hyp_text or "").split()
    n, m = len(a), len(b)
    # dp[i][j] = (edits, sub, ins, del)
    prev = [(j, 0, j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, 0, i)] + [None] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            d0 = prev[j - 1]
            if ai == b[j - 1]:
                best = d0
            else:
                best = (d0[0] + 1, d0[1] + 1, d0[2], d0[3])
            up = prev[j]
            cand = (up[0] + 1, up[1], up[2], up[3] + 1)  # delete ref word
            if cand[0] < best[0]:
                best = cand
            lf = cur[j - 1]
            cand = (lf[0] + 1, lf[1], lf[2] + 1, lf[3])  # insert hyp word
            if cand[0] < best[0]:
                best = cand
            cur[j] = best
        prev = cur
    e, s, ins, dl = prev[m]
    return {"edits": int(e), "sub": int(s), "ins": int(ins), "del": int(dl)}


def loop_diag(text: str, token_ids: list[int], greedy_n_tokens: int | None = None) -> dict:
    # consecutive identical tokens
    max_run = 0
    run = 0
    prev = None
    for tok in token_ids:
        if tok == prev:
            run += 1
        else:
            run = 1
            prev = tok
        if run > max_run:
            max_run = run
    words = (text or "").split()
    max_4gram = 0
    if len(words) >= 4:
        counts: dict[tuple, int] = {}
        for i in range(len(words) - 3):
            g = tuple(words[i:i + 4])
            c = counts.get(g, 0) + 1
            counts[g] = c
            if c > max_4gram:
                max_4gram = c
    ratio = (len(token_ids) / greedy_n_tokens) if greedy_n_tokens else None
    long_blowup = bool(
        greedy_n_tokens is not None and
        (len(token_ids) > 3 * greedy_n_tokens + 10 or len(token_ids) > 2.5 * greedy_n_tokens + 30)
    )
    loop = bool(max_run >= 8 or max_4gram >= 5 or long_blowup)
    return {
        "max_consec_token_run": int(max_run), "max_word_4gram_count": int(max_4gram),
        "token_ratio_vs_greedy": (float(ratio) if ratio is not None else None),
        "long_blowup": long_blowup, "loop": loop,
    }


def summarize_safe(join_logs: list[dict], h_thresh: float = H_THRESH) -> dict:
    """Aggregate TDT-SAFE duration statistics from a greedy pass."""
    n = len(join_logs)
    if n == 0:
        return {"n_joins": 0}
    Hn = np.array([r["Hn"] for r in join_logs], dtype=np.float64)
    E = np.array([r["E"] for r in join_logs], dtype=np.float64)
    sd = np.array([r["sd"] for r in join_logs], dtype=np.float64)
    darg = np.array([r["d"] for r in join_logs], dtype=np.int64)
    dsafe = np.array([r["ds"] for r in join_logs], dtype=np.int64)
    pd = np.array([r["pd"] for r in join_logs], dtype=np.float64)
    h_hist = np.bincount(darg, minlength=5).tolist()
    ds_hist = np.bincount(dsafe, minlength=5).tolist()
    out = {
        "n_joins": n, "h_thresh": h_thresh,
        "frontier_primary": FRONTIER_PRIMARY, "frontier_primary_def": "t % 16 >= 12 (last 25% of 16-frame/1.28 s U24 local chunk)",
        "frontier_alt": FRONTIER_ALT, "frontier_alt_def": "t % 40 >= 30 (last 25% of 40-frame/3.2 s lookahead window)",
        "pH_norm": {"mean": float(Hn.mean()), "p50": float(np.median(Hn)), "p90": float(np.percentile(Hn, 90)), "max": float(Hn.max())},
        "p_high_entropy": float((Hn > h_thresh).mean()),
        "E_d": {"mean": float(E.mean()), "std": float(E.std())},
        "sigma_d": {"mean": float(sd.mean())},
        "mean_pd": [float(x) for x in pd.mean(axis=0)],
        "argmax_d_hist": {str(i): int(h_hist[i]) for i in range(5)},
        "d_safe_hist": {str(i): int(ds_hist[i]) for i in range(5)},
        "dsafe_lt_dargmax_count": int((dsafe < darg).sum()),
        "dsafe_ne_dargmax_count": int((dsafe != darg).sum()),
    }
    for mode, key_f, key_tr, key_ch in (("chunk16", "f16", "tr16", "ch16"), ("look40", "f40", "tr40", "ch40")):
        f = np.array([r[key_f] for r in join_logs], dtype=bool)
        tr = np.array([r[key_tr] for r in join_logs], dtype=bool)
        ch = np.array([r[key_ch] for r in join_logs], dtype=bool)
        d = {
            "n_frontier": int(f.sum()), "frontier_fraction": float(f.mean()),
            "n_triggers": int(tr.sum()), "trigger_fraction_overall": float(tr.mean()),
            "trigger_fraction_within_frontier": float(tr.sum() / f.sum()) if f.sum() else 0.0,
            "n_changed_d": int(ch.sum()), "changed_fraction_overall": float(ch.mean()),
            "frontier_H_norm_mean": float(Hn[f].mean()) if f.sum() else None,
            "frontier_p_high_entropy": float((Hn[f] > h_thresh).mean()) if f.sum() else None,
        }
        if tr.sum():
            pdt = pd[tr]
            d.update({
                "triggers_pd_mean": [float(x) for x in pdt.mean(axis=0)],
                "triggers_H_norm_mean": float(Hn[tr].mean()),
                "triggers_E_d_mean": float(E[tr].mean()),
                "triggers_sigma_d_mean": float(sd[tr].mean()),
                "triggers_argmax_d_hist": {str(i): int((darg[tr] == i).sum()) for i in range(5)},
                "triggers_dsafe_hist": {str(i): int((dsafe[tr] == i).sum()) for i in range(5)},
                "triggers_delta_d_mean": float((darg[tr] - dsafe[tr]).mean()),
                "triggers_changed_d": int(ch[tr].sum()),
            })
        else:
            d.update({"triggers_pd_mean": None, "triggers_H_norm_mean": None, "triggers_E_d_mean": None,
                      "triggers_sigma_d_mean": None, "triggers_argmax_d_hist": None,
                      "triggers_dsafe_hist": None, "triggers_delta_d_mean": None, "triggers_changed_d": 0})
        out[f"mode_{mode}"] = d
    jd = np.array([r.get("jd", 0.0) for r in join_logs], dtype=np.float64)
    out["joint_1030_lse_delta"] = {
        "mean": float(jd.mean()), "std": float(jd.std()), "min": float(jd.min()), "max": float(jd.max()),
        "note": "lse(all 1030 logits) - (lse(vocab 1025)+lse(dur 5)) at greedy joins; joint normalization leaves both argmaxes invariant so B=1 greedy text is unchanged; scores would shift by this delta per join.",
    }
    return out


# ----------------------------------------------------------------------------
# dataset loading
# ----------------------------------------------------------------------------

def load_dataset(which: str, repo: Path):
    """Return (npz_path, items) where items = [meta dict with 'npz_key','set','idx','ref','dur_s','subset','group']."""
    if which == "libri90":
        meta = json.loads(LIBRI_META.read_text(encoding="utf-8"))
        items = []
        for m in meta:
            set_name = str(m["set"])
            idx = int(m["idx"])
            subset = "clean" if set_name == "test-clean" else ("other" if set_name == "test-other" else set_name)
            items.append({
                "npz_key": f"f_{set_name}__{idx}", "set": set_name, "idx": idx,
                "ref": str(m.get("ref", "")), "dur_s": m.get("dur_s"),
                "subset": subset, "group": "libri", "meta_key": f"{set_name}:{idx}",
            })
        return LIBRI_NPZ, items
    if which == "whole117":
        libri = json.loads(LIBRI_META.read_text(encoding="utf-8"))
        longm = json.loads(LONG_META.read_text(encoding="utf-8"))
        items = []
        for m in libri:
            set_name = str(m["set"]); idx = int(m["idx"])
            subset = "clean" if set_name == "test-clean" else ("other" if set_name == "test-other" else set_name)
            items.append({
                "npz_key": f"ss_{set_name}__{idx}", "set": set_name, "idx": idx,
                "ref": str(m.get("ref", "")), "dur_s": m.get("dur_s"),
                "subset": subset, "group": "libri", "meta_key": f"{set_name}:{idx}",
            })
        for m in longm:
            mk = str(m["key"])
            grp, idxs = mk.split(":")
            idx = int(idxs)
            if grp == "known":
                npz_key = f"ss_known__{idx}"
                group = "known"
                subset = "known"
            elif grp == "test-clean_long":
                npz_key = f"ss_test-clean_long__{idx}"
                group = "long_clean"; subset = "clean"
            elif grp == "test-other_long":
                npz_key = f"ss_test-other_long__{idx}"
                group = "long_other"; subset = "other"
            else:
                raise ValueError(mk)
            items.append({
                "npz_key": npz_key, "set": str(m["set"]), "idx": idx,
                "ref": str(m.get("ref", "")), "dur_s": m.get("dur_s"),
                "subset": subset, "group": group, "meta_key": mk,
            })
        return WHOLE_NPZ, items
    raise ValueError(which)


def metric_groups(which: str) -> list[tuple[str, callable]]:
    if which == "libri90":
        return [
            ("overall", lambda r: True),
            ("clean", lambda r: r["subset"] == "clean"),
            ("other", lambda r: r["subset"] == "other"),
        ]
    return [
        ("overall117", lambda r: True),
        ("libri90", lambda r: r["group"] == "libri"),
        ("libri_clean", lambda r: r["group"] == "libri" and r["subset"] == "clean"),
        ("libri_other", lambda r: r["group"] == "libri" and r["subset"] == "other"),
        ("known7", lambda r: r["group"] == "known"),
        ("long20", lambda r: r["group"] in ("long_clean", "long_other")),
    ]


# ----------------------------------------------------------------------------
# evaluation plumbing
# ----------------------------------------------------------------------------

def eval_beam_config(rt, tdt, items, npz_path, cfg: dict, progress_tag: str = "") -> dict:
    """Run greedy + beam cfg over items; returns part-dict with summary + utts rows."""
    enc_dim = rt["ENC_DIM"]
    frame_s = rt["FRAME_S"]
    whisper_norm = rt["whisper_norm"]
    ed = rt["edit_distance"]
    corpus_wer = rt["corpus_wer"]
    corpus_cer = rt["corpus_cer"]
    mode = cfg["mode"]
    beam = int(cfg["beam"])
    topk = int(cfg["topk"])
    tau_v = float(cfg["tau_v"])
    rows = []
    t0_all = time.perf_counter()
    with np.load(npz_path, allow_pickle=False) as z:
        zpresent = set(z.files)
        for ii, m in enumerate(items):
            key = m["npz_key"]
            if key not in zpresent:
                raise KeyError(f"{key} missing from {npz_path}")
            t_load0 = time.perf_counter()
            raw = z[key]
            frames = np.ascontiguousarray(np.asarray(raw, dtype=np.float32))
            del raw
            if frames.ndim != 2 or frames.shape[1] != enc_dim:
                raise ValueError(f"{key}: bad frames shape {frames.shape}")
            T = int(frames.shape[0])
            load_s = time.perf_counter() - t_load0
            dur_s = float(m["dur_s"]) if m.get("dur_s") is not None else T * frame_s
            # greedy + same-scorer path scores
            tg0 = time.perf_counter()
            g = greedy_decode(tdt, frames, enc_dim=enc_dim, collect_safe=True)
            greedy_s = time.perf_counter() - tg0
            score_ind = g["score_independent"]
            score_semi = g["score_semimarkov_path"]
            greedy_anchor_score = score_semi if mode == "semimarkov" else score_ind
            greedy_edits, ref_words = word_edits(whisper_norm, ed, m["ref"], g["text"])
            greedy_ops = edit_ops(whisper_norm, m["ref"], g["text"])
            greedy_loop = loop_diag(g["text"], g["token_ids"])
            # beam
            tb0 = time.perf_counter()
            bm = beam_decode(tdt, frames, enc_dim=enc_dim, beam=beam, topk=topk, tau_v=tau_v,
                             mode=mode, greedy_tokens=g["token_ids"], greedy_text=g["text"],
                             greedy_score_same_scorer=greedy_anchor_score)
            beam_s = time.perf_counter() - tb0
            del frames
            # score outputs
            def _score_out(tokens, text):
                e, w = word_edits(whisper_norm, ed, m["ref"], text)
                evg, _ = word_edits(whisper_norm, ed, g["text"], text)
                ops = edit_ops(whisper_norm, m["ref"], text)
                ldg = loop_diag(text, tokens, g["n_tokens"])
                raw_diff = bool(text != g["text"])
                norm_diff = bool(whisper_norm(text) != whisper_norm(g["text"]))
                return {
                    "text": text, "n_tokens": len(tokens), "tokens": tokens,
                    "edits_ref": int(e), "ref_words": int(w), "edits_vs_greedy": int(evg),
                    "ops": ops, "empty": bool(len(tokens) == 0 or not (text or "").strip()),
                    "loop": bool(ldg["loop"]), "loop_diag": ldg,
                    "raw_changed_vs_greedy": raw_diff, "norm_changed_vs_greedy": norm_diff,
                }
            out_raw = _score_out(bm["token_ids"], bm["text"])
            out_anch = _score_out(bm["anchored"]["tokens"], bm["anchored"]["text"])
            rule_rows = {}
            for rname, rval in bm["rules"].items():
                if rname == "raw":
                    continue
                e, w = word_edits(whisper_norm, ed, m["ref"], rval["text"])
                evg, _ = word_edits(whisper_norm, ed, g["text"], rval["text"])
                rule_rows[rname] = {
                    "text": rval["text"], "n_tokens": rval["n_tokens"], "score": rval["score"],
                    "raw_score": rval["raw_score"], "edits_ref": int(e),
                    "edits_vs_greedy": int(evg), "empty": bool(rval["n_tokens"] == 0),
                }
            row = {
                "key": key, "meta_key": m["meta_key"], "set": m["set"], "idx": m["idx"],
                "subset": m["subset"], "group": m["group"], "ref": m["ref"],
                "dur_s": dur_s, "T": T,
                "greedy_text": g["text"], "greedy_tokens": g["token_ids"], "greedy_n_tokens": g["n_tokens"],
                "greedy_joins": g["joins"], "greedy_decoder_calls": g["decoder_calls"],
                "greedy_edits_ref": int(greedy_edits), "ref_words": int(ref_words),
                "greedy_ops": greedy_ops, "greedy_empty": bool(g["n_tokens"] == 0),
                "greedy_loop": bool(greedy_loop["loop"]), "greedy_loop_diag": greedy_loop,
                "greedy_score_independent": float(score_ind), "greedy_score_semimarkov_path": float(score_semi),
                "greedy_score_same_scorer": float(greedy_anchor_score),
                "beam_raw": {k: v for k, v in out_raw.items() if k != "tokens"},
                "beam_raw_tokens": out_raw["tokens"],
                "beam_anchored": {k: v for k, v in out_anch.items() if k != "tokens"},
                "beam_anchored_tokens": out_anch["tokens"],
                "anchored_used_greedy": bool(bm["anchored"]["used_greedy"]),
                "anchored_reason": bm["anchored"]["reason"],
                "beam_raw_empty": bool(bm["raw_best_was_empty"]),
                "empty_finished": bool(bm["empty_finished"]),
                "greedy_anchor_score": bm["greedy_anchor_score"],
                "greedy_anchor_source": bm["greedy_anchor_source"],
                "greedy_finished_score": bm["greedy_finished_score"],
                "beam_stats": {
                    "joiner_calls": bm["stats"]["joiner_calls"],
                    "joiner_cache_hits": bm["stats"]["joiner_cache_hits"],
                    "predictor_calls": bm["stats"]["predictor_calls"],
                    "beam_expansions": bm["stats"]["beam_expansions"],
                    "finished_candidates": bm["stats"]["finished_candidates"],
                    "finished_hypotheses": bm["finished_hypotheses"],
                    "nodes_created": bm["nodes_created"],
                },
                "rules": rule_rows,
                "timing": {"load_s": load_s, "greedy_s": greedy_s, "beam_s": beam_s},
            }
            rows.append(row)
            if (ii + 1) % 10 == 0 or (ii + 1) == len(items):
                print(f"[{progress_tag} {ii+1}/{len(items)}] {key} T={T} g_tok={g['n_tokens']} b_tok={len(bm['token_ids'])} "
                      f"edits g/raw/anch={greedy_edits}/{out_raw['edits_ref']}/{out_anch['edits_ref']} "
                      f"beam_s={beam_s:.2f} elapsed={time.perf_counter()-t0_all:.1f}s", flush=True)
            if (ii + 1) % 10 == 0:
                gc.collect()
    total_s = time.perf_counter() - t0_all
    return {
        "config": cfg, "dataset": cfg["dataset"], "rows": rows, "elapsed_s": total_s,
    }


def summarize_part(part: dict) -> dict:
    rows = part["rows"]
    cfg = part["config"]
    which = cfg["dataset"]
    groups = metric_groups(which)
    whisper_norm = globals().get("_WHISPER_NORM")  # set by caller for frost scoring; not used here

    def subset_rows(pred):
        return [r for r in rows if pred(r)]

    def sum_greedy(rs):
        e = sum(r["greedy_edits_ref"] for r in rs)
        w = sum(r["ref_words"] for r in rs)
        return {"n_utts": len(rs), "edits": e, "ref_words": w,
                "wer": (e / w) if w else None,
                "empties": sum(1 for r in rs if r["greedy_empty"]),
                "loops": sum(1 for r in rs if r["greedy_loop"])}

    def sum_out(rs, field):
        e = sum(r[field]["edits_ref"] for r in rs)
        w = sum(r["ref_words"] for r in rs)
        saved = sum(r["greedy_edits_ref"] - r[field]["edits_ref"] for r in rs)
        ge = sum(r["greedy_edits_ref"] for r in rs)
        helped = sum(1 for r in rs if r[field]["edits_ref"] < r["greedy_edits_ref"])
        hurt = sum(1 for r in rs if r[field]["edits_ref"] > r["greedy_edits_ref"])
        changed_raw = sum(1 for r in rs if r[field]["raw_changed_vs_greedy"])
        changed_norm = sum(1 for r in rs if r[field]["norm_changed_vs_greedy"])
        evg = sum(r[field]["edits_vs_greedy"] for r in rs)
        ops = {"sub": sum(r[field]["ops"]["sub"] for r in rs),
               "ins": sum(r[field]["ops"]["ins"] for r in rs),
               "del": sum(r[field]["ops"]["del"] for r in rs)}
        empties = sum(1 for r in rs if r[field]["empty"])
        loops = sum(1 for r in rs if r[field]["loop"])
        return {
            "n_utts": len(rs), "edits_ref": e, "ref_words": w, "wer": (e / w) if w else None,
            "net_edits_saved_vs_greedy": int(saved),
            "relative_edit_cut_vs_greedy": (saved / ge) if ge else None,
            "helped_utts": helped, "hurt_utts": hurt, "neutral_utts": len(rs) - helped - hurt,
            "changed_utts_raw": changed_raw, "changed_utts_whisper_norm": changed_norm,
            "word_edits_vs_greedy_whisper": int(evg),
            "ops_vs_ref": ops, "empties": empties, "loops": loops,
            "empty_utts": [r["key"] for r in rs if r[field]["empty"]],
            "loop_utts": [r["key"] for r in rs if r[field]["loop"]],
            "total_hyp_tokens": sum(r[field]["n_tokens"] for r in rs),
        }

    summary_groups = {}
    for gname, pred in groups:
        rs = subset_rows(pred)
        if not rs:
            continue
        gs = sum_greedy(rs)
        raw = sum_out(rs, "beam_raw")
        anch = sum_out(rs, "beam_anchored")
        rule_sum = {}
        rule_names = list(rs[0]["rules"].keys())
        for rn in rule_names:
            re_ = sum(r["rules"][rn]["edits_ref"] for r in rs)
            evg = sum(r["rules"][rn]["edits_vs_greedy"] for r in rs)
            changed = sum(1 for r in rs if r["rules"][rn]["text"] != r["greedy_text"])
            empt = sum(1 for r in rs if r["rules"][rn]["empty"])
            saved = gs["edits"] - re_
            rule_sum[rn] = {
                "edits_ref": int(re_), "wer": (re_ / gs["ref_words"]) if gs["ref_words"] else None,
                "net_edits_saved_vs_greedy": int(saved),
                "relative_edit_cut_vs_greedy": (saved / gs["edits"]) if gs["edits"] else None,
                "changed_utts_raw": changed, "word_edits_vs_greedy_whisper": int(evg), "empties": empt,
            }
        summary_groups[gname] = {
            "n_utts": len(rs), "greedy": gs, "beam_raw": raw, "beam_anchored": anch,
            "diagnostic_rules": rule_sum,
        }
    agg_stats = {
        "greedy_joins_total": sum(r["greedy_joins"] for r in rows),
        "greedy_decoder_calls_total": sum(r["greedy_decoder_calls"] for r in rows),
        "beam_joiner_calls_total": sum(r["beam_stats"]["joiner_calls"] for r in rows),
        "beam_joiner_cache_hits_total": sum(r["beam_stats"]["joiner_cache_hits"] for r in rows),
        "beam_predictor_calls_total": sum(r["beam_stats"]["predictor_calls"] for r in rows),
        "beam_expansions_total": sum(r["beam_stats"]["beam_expansions"] for r in rows),
        "beam_finished_hypotheses_total": sum(r["beam_stats"]["finished_hypotheses"] for r in rows),
        "greedy_wall_s": sum(r["timing"]["greedy_s"] for r in rows),
        "beam_wall_s": sum(r["timing"]["beam_s"] for r in rows),
        "audio_s": sum(r["dur_s"] for r in rows),
        "greedy_rtf": (sum(r["timing"]["greedy_s"] for r in rows) / sum(r["dur_s"] for r in rows)) if rows else None,
        "beam_rtf": (sum(r["timing"]["beam_s"] for r in rows) / sum(r["dur_s"] for r in rows)) if rows else None,
        "anchored_used_greedy_utts": sum(1 for r in rows if r["anchored_used_greedy"]),
        "greedy_loop_utts": [r["key"] for r in rows if r["greedy_loop"]],
        "greedy_empty_utts": [r["key"] for r in rows if r["greedy_empty"]],
    }
    return {"config": cfg, "summary": summary_groups, "aggregate": agg_stats, "elapsed_s": part["elapsed_s"]}


def frost_wer_bundle(rt, rows, text_getter):
    refs = [r["ref"] for r in rows]
    hyps = [text_getter(r) for r in rows]
    return {"corpus_wer": rt["corpus_wer"](refs, hyps), "corpus_cer": rt["corpus_cer"](refs, hyps)}


def eval_greedy_safe(rt, tdt, items, npz_path, *, collect_join_log: bool = True, tag: str = "greedy") -> dict:
    """Greedy baseline with free TDT-SAFE logging, batch_tdt sanity, forced-d_safe arms."""
    enc_dim = rt["ENC_DIM"]
    frame_s = rt["FRAME_S"]
    whisper_norm = rt["whisper_norm"]
    ed = rt["edit_distance"]
    rows = []
    join_logs_all = []
    join_log_offsets = []
    sanity_elapsed = 0.0
    t0_all = time.perf_counter()
    with np.load(npz_path, allow_pickle=False) as z:
        for ii, m in enumerate(items):
            key = m["npz_key"]
            raw = z[key]
            frames = np.ascontiguousarray(np.asarray(raw, dtype=np.float32))
            del raw
            T = int(frames.shape[0])
            dur_s = float(m["dur_s"]) if m.get("dur_s") is not None else T * frame_s
            tg0 = time.perf_counter()
            g = greedy_decode(tdt, frames, enc_dim=enc_dim, collect_safe=True)
            greedy_s = time.perf_counter() - tg0
            sanity = verify_greedy_sanity(tdt, frames, g, key, rt["batch_tdt"])
            sanity_elapsed += sanity["elapsed_s"]
            e, w = word_edits(whisper_norm, ed, m["ref"], g["text"])
            ops = edit_ops(whisper_norm, m["ref"], g["text"])
            ldg = loop_diag(g["text"], g["token_ids"])
            if collect_join_log:
                join_log_offsets.append({"key": key, "offset": len(join_logs_all), "n": len(g["join_log"])})
                join_logs_all.extend(g["join_log"])
            # forced-d_safe arms: primary chunk16 and alt look40
            arms = {}
            for arm_name, fmode in (("safe_chunk16", "chunk16"), ("safe_look40", "look40")):
                ta0 = time.perf_counter()
                ga = greedy_decode(tdt, frames, enc_dim=enc_dim, collect_safe=False,
                                   override_safe=True, h_thresh=H_THRESH, frontier_mode=fmode)
                arm_s = time.perf_counter() - ta0
                ea, wa = word_edits(whisper_norm, ed, m["ref"], ga["text"])
                opsa = edit_ops(whisper_norm, m["ref"], ga["text"])
                ldga = loop_diag(ga["text"], ga["token_ids"], g["n_tokens"])
                evg, _ = word_edits(whisper_norm, ed, g["text"], ga["text"])
                arms[arm_name] = {
                    "text": ga["text"], "tokens": ga["token_ids"], "n_tokens": ga["n_tokens"],
                    "joins": ga["joins"], "decoder_calls": ga["decoder_calls"],
                    "triggers": ga["triggers"], "overrides_changed": ga["overrides_changed"],
                    "edits_ref": int(ea), "edits_vs_greedy": int(evg), "ops": opsa,
                    "raw_changed_vs_greedy": bool(ga["text"] != g["text"]),
                    "norm_changed_vs_greedy": bool(whisper_norm(ga["text"]) != whisper_norm(g["text"])),
                    "empty": bool(ga["n_tokens"] == 0 or not ga["text"].strip()),
                    "loop": bool(ldga["loop"]), "loop_diag": ldga, "wall_s": arm_s,
                }
            row = {
                "key": key, "meta_key": m["meta_key"], "set": m["set"], "idx": m["idx"],
                "subset": m["subset"], "group": m["group"], "ref": m["ref"], "T": T, "dur_s": dur_s,
                "text": g["text"], "tokens": g["token_ids"], "n_tokens": g["n_tokens"],
                "joins": g["joins"], "decoder_calls": g["decoder_calls"],
                "edits_ref": int(e), "ref_words": int(w), "ops": ops,
                "empty": bool(g["n_tokens"] == 0 or not g["text"].strip()),
                "loop": bool(ldg["loop"]), "loop_diag": ldg,
                "score_independent": g["score_independent"], "score_semimarkov_path": g["score_semimarkov_path"],
                "n_triggers_chunk16": sum(1 for r in g["join_log"] if r["tr16"]),
                "n_triggers_look40": sum(1 for r in g["join_log"] if r["tr40"]),
                "n_changed_chunk16": sum(1 for r in g["join_log"] if r["ch16"]),
                "n_changed_look40": sum(1 for r in g["join_log"] if r["ch40"]),
                "safe_arms": arms,
                "timing": {"greedy_s": greedy_s, "sanity_s": sanity["elapsed_s"]},
            }
            rows.append(row)
            if (ii + 1) % 15 == 0 or (ii + 1) == len(items):
                print(f"[{tag} {ii+1}/{len(items)}] {key} T={T} joins={g['joins']} tok={g['n_tokens']} "
                      f"edits={e} trig16={row['n_triggers_chunk16']} trig40={row['n_triggers_look40']} elapsed={time.perf_counter()-t0_all:.1f}s",
                      flush=True)
    total_s = time.perf_counter() - t0_all
    safe_summary = summarize_safe(join_logs_all, H_THRESH) if join_logs_all else {}
    # arm summaries
    arm_summary = {}
    for arm_name in ("safe_chunk16", "safe_look40"):
        ge = sum(r["edits_ref"] for r in rows)
        ae = sum(r["safe_arms"][arm_name]["edits_ref"] for r in rows)
        gw = sum(r["ref_words"] for r in rows)
        gj = sum(r["joins"] for r in rows)
        aj = sum(r["safe_arms"][arm_name]["joins"] for r in rows)
        arm_summary[arm_name] = {
            "edits_ref": int(ae), "ref_words": int(gw), "wer": (ae / gw) if gw else None,
            "net_edits_saved_vs_greedy": int(ge - ae),
            "relative_edit_cut_vs_greedy": ((ge - ae) / ge) if ge else None,
            "joins": int(aj), "join_growth_pct": (100.0 * (aj - gj) / gj) if gj else None,
            "helped_utts": sum(1 for r in rows if r["safe_arms"][arm_name]["edits_ref"] < r["edits_ref"]),
            "hurt_utts": sum(1 for r in rows if r["safe_arms"][arm_name]["edits_ref"] > r["edits_ref"]),
            "changed_utts_raw": sum(1 for r in rows if r["safe_arms"][arm_name]["raw_changed_vs_greedy"]),
            "changed_utts_whisper_norm": sum(1 for r in rows if r["safe_arms"][arm_name]["norm_changed_vs_greedy"]),
            "word_edits_vs_greedy_whisper": sum(r["safe_arms"][arm_name]["edits_vs_greedy"] for r in rows),
            "empties": sum(1 for r in rows if r["safe_arms"][arm_name]["empty"]),
            "loops": sum(1 for r in rows if r["safe_arms"][arm_name]["loop"]),
            "triggers": sum(r["safe_arms"][arm_name]["triggers"] for r in rows),
            "overrides_changed": sum(r["safe_arms"][arm_name]["overrides_changed"] for r in rows),
            "trigger_fraction": (sum(r["safe_arms"][arm_name]["triggers"] for r in rows) / aj) if aj else None,
            "changed_utts": [
                {"key": r["key"], "greedy_edits": r["edits_ref"], "arm_edits": r["safe_arms"][arm_name]["edits_ref"],
                 "edits_vs_greedy": r["safe_arms"][arm_name]["edits_vs_greedy"],
                 "greedy_text": r["text"], "arm_text": r["safe_arms"][arm_name]["text"]}
                for r in rows if r["safe_arms"][arm_name]["raw_changed_vs_greedy"]
            ],
        }
    greedy_summary = {
        "n_utts": len(rows),
        "edits_ref": sum(r["edits_ref"] for r in rows),
        "ref_words": sum(r["ref_words"] for r in rows),
        "wer": sum(r["edits_ref"] for r in rows) / sum(r["ref_words"] for r in rows),
        "joins": sum(r["joins"] for r in rows),
        "decoder_calls": sum(r["decoder_calls"] for r in rows),
        "empties": sum(1 for r in rows if r["empty"]),
        "loops": sum(1 for r in rows if r["loop"]),
        "wall_s": sum(r["timing"]["greedy_s"] for r in rows),
        "sanity_elapsed_s": sanity_elapsed,
        "sanity_ok": True,
        "sanity_checked_utts": len(rows),
    }
    greedy_summary["rtf"] = greedy_summary["wall_s"] / sum(r["dur_s"] for r in rows)
    return {
        "config": {"dataset": tag}, "rows": rows, "greedy_summary": greedy_summary,
        "tdt_safe": {"threshold": H_THRESH, "frontier_primary": FRONTIER_PRIMARY,
                     "frontier_alt": FRONTIER_ALT, "baseline_summary": safe_summary,
                     "arms": arm_summary},
        "join_log_offsets": join_log_offsets, "join_logs": join_logs_all if collect_join_log else [],
        "elapsed_s": total_s,
    }


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------

def stage_greedy_safe(rt, tdt, args):
    npz, items = load_dataset("libri90", Path(args.repo))
    part = eval_greedy_safe(rt, tdt, items, npz, collect_join_log=True, tag="greedy_libri90")
    # wave12 greedy cross-check
    cross = {"available": False}
    if W12_BEAM_JSON.exists():
        w12 = json.loads(W12_BEAM_JSON.read_text(encoding="utf-8"))
        by_key = {r["key"]: r for r in w12["utts"]}
        mism_text = mism_tokens = mism_joins = 0
        for r in part["rows"]:
            w = by_key.get(r["key"])
            if w is None:
                continue
            if w["greedy_text"] != r["text"]:
                mism_text += 1
            if w["greedy_tokens"] != r["tokens"]:
                mism_tokens += 1
            if int(w["greedy_joins"]) != int(r["joins"]):
                mism_joins += 1
        cross = {
            "available": True, "path": str(W12_BEAM_JSON), "n_compared": len(by_key),
            "mismatch_text": mism_text, "mismatch_tokens": mism_tokens, "mismatch_joins": mism_joins,
            "wave12_greedy_summary_wer": w12["summary"]["greedy"]["overall"]["whisper_wer"],
            "wave12_greedy_edits": w12["greedy"]["overall"]["whisper_wer"]["edits"],
            "wave12_greedy_ref_words": w12["greedy"]["overall"]["whisper_wer"]["ref_words"],
            "wave12_greedy_joins": w12["timing"]["greedy_joins_total"],
        }
    # WER bundles (whisper via metrics_fn + frost)
    rows = part["rows"]
    metrics_rows = [{"ref": r["ref"], "text": r["text"]} for r in rows]
    wb = rt["metrics_fn"](metrics_rows, "text", rt["whisper_norm"])
    part["greedy_wer_bundle"] = {"whisper": wb["whisper_wer"], "frost": wb["frost"]}
    part["wave12_greedy_crosscheck"] = cross
    out = PARTS / "greedy_safe_libri90.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out} size={out.stat().st_size/1024:.0f}KB")
    return 0


def stage_parity(rt, tdt, args):
    npz, items = load_dataset("libri90", Path(args.repo))
    enc_dim = rt["ENC_DIM"]
    whisper_norm = rt["whisper_norm"]
    ed = rt["edit_distance"]
    configs = [
        {"name": "argmaxd_B1_top1_tau0", "mode": "argmaxd", "beam": 1, "topk": 1, "tau_v": 0.0},
        {"name": "semimarkov_B1_top1_tau0", "mode": "semimarkov", "beam": 1, "topk": 1, "tau_v": 0.0},
    ]
    results = {}
    t0_all = time.perf_counter()
    for cfg in configs:
        rows = []
        for ii, m in enumerate(items):
            with np.load(npz, allow_pickle=False) as z:
                frames = np.ascontiguousarray(np.asarray(z[m["npz_key"]], dtype=np.float32))
            g = greedy_decode(tdt, frames, enc_dim=enc_dim, collect_safe=True)
            same_scorer = g["score_semimarkov_path"] if cfg["mode"] == "semimarkov" else g["score_independent"]
            tb0 = time.perf_counter()
            bm = beam_decode(tdt, frames, enc_dim=enc_dim, beam=cfg["beam"], topk=cfg["topk"], tau_v=cfg["tau_v"],
                             mode=cfg["mode"], greedy_tokens=g["token_ids"], greedy_text=g["text"],
                             greedy_score_same_scorer=same_scorer)
            beam_s = time.perf_counter() - tb0
            toks = bm["token_ids"]
            text = bm["text"]
            e, w = word_edits(whisper_norm, ed, m["ref"], text)
            ge, _ = word_edits(whisper_norm, ed, m["ref"], g["text"])
            evg, _ = word_edits(whisper_norm, ed, g["text"], text)
            rows.append({
                "key": m["npz_key"], "greedy_text": g["text"], "greedy_tokens": g["token_ids"],
                "beam_text": text, "beam_tokens": toks, "text_match": bool(text == g["text"]),
                "tokens_match": bool(toks == g["token_ids"]),
                "n_tokens_greedy": g["n_tokens"], "n_tokens_beam": len(toks),
                "greedy_edits_ref": int(ge), "beam_edits_ref": int(e), "edits_vs_greedy": int(evg),
                "beam_s": beam_s, "beam_stats": bm["stats"],
                "anchored_used_greedy": bm["anchored"]["used_greedy"], "anchored_reason": bm["anchored"]["reason"],
                "beam_raw_empty": bm["raw_best_was_empty"],
            })
            if (ii + 1) % 30 == 0:
                print(f"[parity {cfg['name']} {ii+1}/{len(items)}] tok_match={sum(1 for r in rows if r['tokens_match'])} "
                      f"text_match={sum(1 for r in rows if r['text_match'])} elapsed={time.perf_counter()-t0_all:.1f}s", flush=True)
            del frames
        n = len(rows)
        results[cfg["name"]] = {
            "config": cfg, "n_utts": n,
            "exact_text_match": sum(1 for r in rows if r["text_match"]),
            "exact_tokens_match": sum(1 for r in rows if r["tokens_match"]),
            "greedy_edits_ref": sum(r["greedy_edits_ref"] for r in rows),
            "beam_edits_ref": sum(r["beam_edits_ref"] for r in rows),
            "word_edits_vs_greedy": sum(r["edits_vs_greedy"] for r in rows),
            "mismatch_utts": [r["key"] for r in rows if not r["tokens_match"]],
            "raw_best_empty_utts": [r["key"] for r in rows if r["beam_raw_empty"]],
            "anchored_used_greedy_utts": sum(1 for r in rows if r["anchored_used_greedy"]),
            "beam_wall_s": sum(r["beam_s"] for r in rows),
            "beam_joiner_calls_total": sum(r["beam_stats"]["joiner_calls"] for r in rows),
            "beam_predictor_calls_total": sum(r["beam_stats"]["predictor_calls"] for r in rows),
            "beam_expansions_total": sum(r["beam_stats"]["beam_expansions"] for r in rows),
            "mismatches": [r for r in rows if not r["tokens_match"]][:10],
            "rows": rows,
        }
    out = PARTS / "parity_libri90.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results}, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out} size={out.stat().st_size/1024:.0f}KB")
    for name, r in results.items():
        print(f"[parity] {name}: exact_text={r['exact_text_match']}/{r['n_utts']} exact_tokens={r['exact_tokens_match']}/{r['n_utts']} "
              f"edits_vs_greedy={r['word_edits_vs_greedy']} empties={len(r['raw_best_empty_utts'])} wall={r['beam_wall_s']:.1f}s")
    return 0


def stage_beam(rt, tdt, args):
    which = args.dataset
    npz, items = load_dataset(which, Path(args.repo))
    widths = [int(x) for x in args.beam_widths.split(",") if x.strip()]
    mode = args.mode
    parts = []
    for B in widths:
        cfg = {
            "dataset": which, "mode": mode, "beam": B, "topk": int(args.topk),
            "tau_v": float(args.tau), "prune": "raw score per frame r-level to B",
            "merge": "logsumexp per (frame, prefix node, r)",
            "primary_rule": "raw", "length_handling": "final selection diagnostics only",
            "anchor": "greedy anchor under same scorer (reported separately)",
            "threads": int(args.threads), "max_tok": int(tdt.MAX_TOK),
        }
        print(f"=== beam stage dataset={which} mode={mode} B={B} topk={cfg['topk']} tau={cfg['tau_v']} ===", flush=True)
        part = eval_beam_config(rt, tdt, items, npz, cfg, progress_tag=f"{which}_{mode}_B{B}")
        part["summary"] = summarize_part(part)["summary"]
        part["aggregate"] = summarize_part(part)["aggregate"]
        # frost WER bundles on raw & anchored
        rows = part["rows"]
        part["greedy_wer_frost"] = frost_wer_bundle(rt, rows, lambda r: r["greedy_text"])
        part["beam_raw_wer_frost"] = frost_wer_bundle(rt, rows, lambda r: r["beam_raw"]["text"])
        part["beam_anchored_wer_frost"] = frost_wer_bundle(rt, rows, lambda r: r["beam_anchored"]["text"])
        # strip large duplicate tokens arrays from rows? keep; write per-config part
        out = PARTS / f"beam_{which}_{mode}_k{cfg['topk']}_tau{cfg['tau_v']}_B{B}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] {out} size={out.stat().st_size/1024:.0f}KB elapsed={part['elapsed_s']:.1f}s", flush=True)
        g = part["summary"][list(part["summary"].keys())[0]]
        print(f"[summary B={B}] greedy_edits={g['greedy']['edits']} raw_edits={g['beam_raw']['edits_ref']} "
              f"raw_saved={g['beam_raw']['net_edits_saved_vs_greedy']} rel_cut={g['beam_raw']['relative_edit_cut_vs_greedy']} "
              f"empties={g['beam_raw']['empties']} loops={g['beam_raw']['loops']} "
              f"anch_saved={g['beam_anchored']['net_edits_saved_vs_greedy']}", flush=True)
        for rn, rv in g["diagnostic_rules"].items():
            print(f"    rule {rn}: edits={rv['edits_ref']} saved={rv['net_edits_saved_vs_greedy']} rel={rv['relative_edit_cut_vs_greedy']} empties={rv['empties']}", flush=True)
        parts.append(str(out))
    return 0


def stage_whole_greedy_safe(rt, tdt, args):
    npz, items = load_dataset("whole117", Path(args.repo))
    part = eval_greedy_safe(rt, tdt, items, npz, collect_join_log=False, tag="greedy_whole117")
    # add summaries per group
    rows = part["rows"]
    groups = []
    for gname, pred in metric_groups("whole117"):
        rs = [r for r in rows if pred(r)]
        ge = sum(r["edits_ref"] for r in rs); gw = sum(r["ref_words"] for r in rs)
        groups.append({
            "group": gname, "n_utts": len(rs), "edits_ref": int(ge), "ref_words": int(gw),
            "wer": (ge / gw) if gw else None,
            "joins": sum(r["joins"] for r in rs),
            "empties": sum(1 for r in rs if r["empty"]), "loops": sum(1 for r in rs if r["loop"]),
            "loop_utts": [r["key"] for r in rs if r["loop"]],
        })
    part["group_summary"] = groups
    out = PARTS / "greedy_safe_whole117.json"
    out.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out} size={out.stat().st_size/1024:.0f}KB")
    return 0


# ----------------------------------------------------------------------------
# report / merge
# ----------------------------------------------------------------------------

def _fmt_pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.3f}%"


def stage_report(rt, args):
    # load all parts
    parts = {}
    for p in sorted(PARTS.glob("*.json")):
        try:
            parts[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[warn] could not parse part {p}: {e}", flush=True)
    payload = {
        "meta": {
            "work_item": "Wave-13 H15 corrected frame-synchronous TDT beam at stop-time + free TDT-SAFE duration logging",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "repo": args.repo, "threads": int(args.threads),
            "no_encoder_loaded": True, "model_sessions": "frozen TDT decoder + joiner int8 ORT sessions only (TDTDecoder)",
            "assets": {
                "libri90_npz": str(LIBRI_NPZ), "libri_meta": str(LIBRI_META),
                "whole117_npz": str(WHOLE_NPZ), "long_meta": str(LONG_META),
            },
            "normalizers": {"primary": "legacy Whisper EnglishTextNormalizer (vendored experiments/full_libri_bench)", "secondary": "frost.wer corpus_wer"},
            "labels": {
                "greedy_2.415pct": "legacy Whisper WER on Libri90 stored U24 frames (42 edits / 1,739 words, 3,979 joins)",
                "greedy_frost_2.803pct": "frost.wer corpus WER for the same greedy outputs",
            },
            "primary_rule": "raw log-score final selection (pre-registered); S/|Y|^alpha and S+beta*|Y| are diagnostics only",
            "pre_registration": {
                "semimarkov_primary": {"topk": 2, "tau_v": 1e-3, "durations": "all 5 (blank d=0,1 merged into skip1; token d=0 same-frame/cap, d=1..4 advance)", "prune": "per frame r-level top-B by raw score", "merge": "logsumexp same (frame,prefix,r)", "B": [2, 4, 8]},
                "parity": ["argmaxd B=1 top1 tau=0 exact greedy anchor", "semimarkov B=1 top1 tau=0 honesty check"],
                "gates": {"kill": "<2% relative edit cut vs greedy edits (or any insertion/repetition/empty blow-up)", "pass": ">=3% relative edit cut on evaluated set with zero empties/loops", "tdt_safe": ">=2 net edits saved, zero empties/loops, join growth <10-15%; kill no edit gain"},
            },
        },
        "parts": {},
        "parity": parts.get("parity_libri90", {}).get("results", {}),
        "greedy_safe": {
            "libri90": {k: v for k, v in parts.get("greedy_safe_libri90", {}).items() if k not in ("rows", "join_logs", "join_log_offsets")},
            "whole117": {k: v for k, v in parts.get("greedy_safe_whole117", {}).items() if k not in ("rows", "join_logs", "join_log_offsets")},
        },
        "tdt_safe_join_log_libri90": parts.get("greedy_safe_libri90", {}).get("join_logs", []),
        "beam_parts": {},
        "rows": {},
    }
    # include rows compactly for greedy_safe & beams
    if "greedy_safe_libri90" in parts:
        payload["rows"]["greedy_safe_libri90"] = parts["greedy_safe_libri90"]["rows"]
    if "greedy_safe_whole117" in parts:
        payload["rows"]["greedy_safe_whole117"] = parts["greedy_safe_whole117"]["rows"]
    for name, p in parts.items():
        if name.startswith("beam_"):
            payload["beam_parts"][name] = {k: v for k, v in p.items() if k != "rows"}
            payload["rows"][name] = p["rows"]
    out_json = WORK / "h15_tdt_beam.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"[saved] {out_json} size={out_json.stat().st_size/1024:.0f}KB")

    # ------------------------- markdown report -------------------------
    L = []
    L.append("# Wave-13 H15 — corrected frame-synchronous TDT beam at stop-time + free TDT-SAFE duration logging\n")
    L.append("Status: MEASURED on stored encoder frames with frozen int8 TDT decoder/joiner ORT sessions (threads=1, no encoder/0.6B loaded). "
             "Primary normalizer: legacy Whisper `EnglishTextNormalizer`; secondary: `frost.wer`. Labels: MEASURED = this run; DERIVED = arithmetic; HYPOTHESIS = untested.\n")
    gs = parts.get("greedy_safe_libri90")
    if gs:
        gsum = gs["greedy_summary"]
        L.append("## 1. Greedy baseline reproduction (Libri90 stored U24 frames)\n")
        L.append(f"- Greedy: {gsum['edits_ref']} edits / {gsum['ref_words']} words = **{_fmt_pct(gsum['wer'])} legacy Whisper WER** (expected 2.415%); "
                 f"frost WER {_fmt_pct(gs['greedy_wer_bundle']['frost']['corpus_wer'])} (expected 2.803%); "
                 f"{gsum['joins']} joins, {gsum['decoder_calls']} predictor calls; batch_tdt sanity {gsum['sanity_checked_utts']}/{gsum['sanity_checked_utts']} exact; "
                 f"empties={gsum['empties']}, loops={gsum['loops']}; greedy wall {gsum['wall_s']:.2f} s, RTF {gsum['rtf']:.4f}.")
        cx = gs.get("wave12_greedy_crosscheck", {})
        if cx.get("available"):
            L.append(f"- Cross-check vs `wave12/beam_b4_libri90.json` greedy rows: n={cx['n_compared']}, text mismatches={cx['mismatch_text']}, "
                     f"token mismatches={cx['mismatch_tokens']}, join mismatches={cx['mismatch_joins']}; wave-12 greedy WER={_fmt_pct(cx['wave12_greedy_summary_wer'])}.")
        L.append("")
    par = payload["parity"]
    if par:
        L.append("## 2. B=1 parity (independent token/duration log-softmax)\n")
        L.append("| parity config | exact text | exact tokens | edits vs greedy (Whisper) | beam empties | joins | predictor calls | wall s |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, r in par.items():
            L.append(f"| {name} | {r['exact_text_match']}/{r['n_utts']} | {r['exact_tokens_match']}/{r['n_utts']} | {r['word_edits_vs_greedy']} | {len(r['raw_best_empty_utts'])} | {r['beam_joiner_calls_total']} | {r['beam_predictor_calls_total']} | {r['beam_wall_s']:.2f} |")
        L.append("")
        L.append("- `argmaxd B=1 top-1 tau=0` applies the exact greedy guards with d*=argmax(ld) and top-1 token: this is the greedy-consistent debug anchor. "
                 "`semimarkov B=1 top-1 tau=0` expands all 5 durations and merges d=0/1 at blank skip-1 by logsumexp; any divergence from greedy is a real model-vs-policy difference (no forced path).")
        if "semimarkov_B1_top1_tau0" in par and par["semimarkov_B1_top1_tau0"]["exact_tokens_match"] < par["semimarkov_B1_top1_tau0"]["n_utts"]:
            L.append(f"- Semi-Markov B=1 differs from greedy on: {', '.join(par['semimarkov_B1_top1_tau0']['mismatch_utts'][:12])}"
                     + (" ..." if len(par['semimarkov_B1_top1_tau0']['mismatch_utts']) > 12 else "") + ".")
        L.append("")
    # beam tables
    beam_parts = [(name, p) for name, p in payload["beam_parts"].items()]
    if beam_parts:
        L.append("## 3. Corrected semi-Markov beam results\n")
        for name, p in beam_parts:
            cfg = p["config"]
            L.append(f"### {name} (`mode={cfg['mode']}`, B={cfg['beam']}, topk={cfg['topk']}, tau_v={cfg['tau_v']}, dataset={cfg['dataset']})\n")
            L.append("| group | n | greedy edits/words/WER | raw edits/WER | raw saved (rel cut) | helped/hurt | raw empties/loops | anchored saved |")
            L.append("|---|---:|---|---:|---:|---:|---:|---:|")
            for gname, g in p["summary"].items():
                gr = g["greedy"]; br = g["beam_raw"]; ba = g["beam_anchored"]
                L.append(f"| {gname} | {g['n_utts']} | {gr['edits']}/{gr['ref_words']}/{_fmt_pct(gr['wer'])} | {br['edits_ref']}/{_fmt_pct(br['wer'])} | "
                         f"{br['net_edits_saved_vs_greedy']} ({_fmt_pct(br['relative_edit_cut_vs_greedy'])}) | {br['helped_utts']}/{br['hurt_utts']} | {br['empties']}/{br['loops']} | "
                         f"{ba['net_edits_saved_vs_greedy']} ({_fmt_pct(ba['relative_edit_cut_vs_greedy'])}) |")
            agg = p["aggregate"]
            L.append("")
            L.append(f"- Cost: greedy joins {agg['greedy_joins_total']}, beam joiner calls {agg['beam_joiner_calls_total']} (cache hits {agg['beam_joiner_cache_hits_total']}), "
                     f"predictor calls {agg['beam_predictor_calls_total']}, expansions {agg['beam_expansions_total']}; "
                     f"greedy wall {agg['greedy_wall_s']:.2f} s, beam wall {agg['beam_wall_s']:.2f} s, beam RTF {agg['beam_rtf']:.4f}.")
            # diagnostic rules overall (first group)
            g0 = p["summary"][list(p["summary"].keys())[0]]
            rtxt = "; ".join(f"{rn}: edits {rv['edits_ref']}, saved {rv['net_edits_saved_vs_greedy']} ({_fmt_pct(rv['relative_edit_cut_vs_greedy'])}), empty {rv['empties']}"
                             for rn, rv in g0["diagnostic_rules"].items())
            L.append(f"- Final-only length diagnostics on {list(p['summary'].keys())[0]} (NOT used for pruning or primary): {rtxt}.")
            changed = [r for r in payload["rows"].get(name, []) if r["beam_raw"]["raw_changed_vs_greedy"]]
            if changed:
                L.append(f"- Raw-changed utts ({len(changed)}): " + "; ".join(
                    f"{r['key']} edits g→raw {r['greedy_edits_ref']}→{r['beam_raw']['edits_ref']} (hyp dist {r['beam_raw']['edits_vs_greedy']})"
                    for r in changed[:15]) + (" ..." if len(changed) > 15 else ""))
            L.append("")
    # TDT-SAFE
    if gs:
        safe = gs["tdt_safe"]
        bs = safe["baseline_summary"]
        L.append("## 4. TDT-SAFE duration logging and greedy forced-d_safe arm\n")
        L.append(f"- Logging scope: every greedy join on Libri90, n={bs['n_joins']} (stored in `h15_tdt_beam.json` → `tdt_safe_join_log_libri90` with p_d(0..4), H_norm, E[d], sigma_d, argmax d, d_safe, frontier/trigger flags).")
        L.append(f"- Threshold H_norm > {bs['h_thresh']} (normalized by log 5). Frontier primary = {bs['frontier_primary']} ({bs['frontier_primary_def']}); alt = {bs['frontier_alt']} ({bs['frontier_alt_def']}).")
        L.append(f"- All joins: mean H_norm {bs['pH_norm']['mean']:.3f} (p50 {bs['pH_norm']['p50']:.3f}, p90 {bs['pH_norm']['p90']:.3f}); high-entropy fraction {_fmt_pct(bs['p_high_entropy'])}; "
                 f"mean p_d = {[round(x, 4) for x in bs['mean_pd']]}; argmax d hist {bs['argmax_d_hist']}; d_safe hist {bs['d_safe_hist']}; d_safe < argmax d on {bs['dsafe_lt_dargmax_count']} joins.")
        for mode in ("chunk16", "look40"):
            d = bs[f"mode_{mode}"]
            L.append(f"- Frontier `{mode}`: {d['n_frontier']} joins ({_fmt_pct(d['frontier_fraction'])}); high-entropy frontier triggers {d['n_triggers']} = **{_fmt_pct(d['trigger_fraction_overall'])} overall** "
                     f"({_fmt_pct(d['trigger_fraction_within_frontier'])} of frontier joins); triggers changing d={d['n_changed_d']}"
                     + (f"; triggers mean H_norm {d['triggers_H_norm_mean']:.3f}, E[d] {d['triggers_E_d_mean']:.3f}, sigma_d {d['triggers_sigma_d_mean']:.3f}, mean delta d {d['triggers_delta_d_mean']:.3f}, trigger d_safe hist {d['triggers_dsafe_hist']}." if d['n_triggers'] else "."))
        L.append("")
        L.append("| forced-d_safe arm | edits/words/WER | net edits saved | rel cut | joins (growth) | changed utts | empties/loops | triggers (fraction) | overrides changing d |")
        L.append("|---|---|---:|---:|---|---:|---:|---|---:|")
        for an, av in safe["arms"].items():
            L.append(f"| {an} | {av['edits_ref']}/{av['ref_words']}/{_fmt_pct(av['wer'])} | {av['net_edits_saved_vs_greedy']} | {_fmt_pct(av['relative_edit_cut_vs_greedy'])} | "
                     f"{av['joins']} ({av['join_growth_pct']:+.2f}%) | {av['changed_utts_raw']} raw / {av['changed_utts_whisper_norm']} norm | {av['empties']}/{av['loops']} | "
                     f"{av['triggers']} ({_fmt_pct(av['trigger_fraction'])}) | {av['overrides_changed']} |")
        L.append("")
        for an, av in safe["arms"].items():
            if av["changed_utts"]:
                L.append(f"- `{an}` changed utts: " + "; ".join(
                    f"{c['key']} edits {c['greedy_edits']}→{c['arm_edits']} (dist {c['edits_vs_greedy']})" for c in av["changed_utts"][:12]))
        L.append("")
    # whole117 extra
    gs_w = parts.get("greedy_safe_whole117")
    if gs_w:
        L.append("## 5. whole_frames_eval.npz (117 whole-file stored frames: 90 Libri + 7 known + 20 long)\n")
        L.append("| group | n | greedy edits/words/WER | joins | empties | loops |")
        L.append("|---|---:|---|---:|---:|---:|")
        for g in gs_w["group_summary"]:
            L.append(f"| {g['group']} | {g['n_utts']} | {g['edits_ref']}/{g['ref_words']}/{_fmt_pct(g['wer'])} | {g['joins']} | {g['empties']} | {g['loops']} |")
        L.append("")
        ws = gs_w["tdt_safe"]["baseline_summary"]
        d16 = ws["mode_chunk16"]; d40 = ws["mode_look40"]
        L.append(f"- TDT-SAFE logging on whole117 greedy joins (n={ws['n_joins']}): trigger fraction chunk16 {_fmt_pct(d16['trigger_fraction_overall'])}, look40 {_fmt_pct(d40['trigger_fraction_overall'])}.")
        for an, av in gs_w["tdt_safe"]["arms"].items():
            L.append(f"- Whole117 `{an}`: edits {av['edits_ref']}/{av['ref_words']} ({_fmt_pct(av['wer'])}) vs greedy {_fmt_pct(gs_w['greedy_summary']['wer'])}, saved {av['net_edits_saved_vs_greedy']}, joins growth {av['join_growth_pct']:+.2f}%, empties/loops {av['empties']}/{av['loops']}.")
        L.append("")
    for name, p in beam_parts:
        if p["config"]["dataset"] != "libri90":
            L.append(f"### Whole-file beam `{name}`\n")
            L.append("| group | n | greedy edits/words/WER | raw edits/WER | raw saved (rel cut) | helped/hurt | raw empties/loops | anchored saved |")
            L.append("|---|---:|---|---:|---:|---:|---:|---:|")
            for gname, g in p["summary"].items():
                gr = g["greedy"]; br = g["beam_raw"]; ba = g["beam_anchored"]
                L.append(f"| {gname} | {g['n_utts']} | {gr['edits']}/{gr['ref_words']}/{_fmt_pct(gr['wer'])} | {br['edits_ref']}/{_fmt_pct(br['wer'])} | "
                         f"{br['net_edits_saved_vs_greedy']} ({_fmt_pct(br['relative_edit_cut_vs_greedy'])}) | {br['helped_utts']}/{br['hurt_utts']} | {br['empties']}/{br['loops']} | {ba['net_edits_saved_vs_greedy']} |")
            L.append("")
    # verdict block
    L.append("## 6. Gate verdict (H15 / doc 07) and recommendation\n")
    verdict_lines = []
    for name, p in beam_parts:
        if p["config"]["dataset"] != "libri90" or p["config"]["mode"] != "semimarkov":
            continue
        g0 = p["summary"]["overall"]
        br = g0["beam_raw"]; gr = g0["greedy"]
        rel = br["relative_edit_cut_vs_greedy"]
        saved = br["net_edits_saved_vs_greedy"]
        if br["empties"] == 0 and br["loops"] == 0 and rel >= 0.03:
            cat = "PASS"
        elif rel < 0.02 or br["empties"] > 0 or br["loops"] > 0:
            cat = "KILL"
        else:
            cat = "FAIL (between kill and pass thresholds)"
        verdict_lines.append(f"- `{name}` (Libri90): raw saved **{saved}** edits ({rel*100:+.2f}% rel cut) vs greedy {gr['edits']} edits; empties {br['empties']}, loops {br['loops']} → **{cat}**.")
        # best diagnostic rule for info
        rules = g0["diagnostic_rules"]
        best_r = max(rules.items(), key=lambda kv: kv[1]["net_edits_saved_vs_greedy"])
        verdict_lines.append(f"  - best diagnostic final rule: `{best_r[0]}` saved {best_r[1]['net_edits_saved_vs_greedy']} edits ({_fmt_pct(best_r[1]['relative_edit_cut_vs_greedy'])}); primary remains raw.")
    L.extend(verdict_lines)
    if gs:
        for an in ("safe_chunk16", "safe_look40"):
            av = gs["tdt_safe"]["arms"][an]
            if av["net_edits_saved_vs_greedy"] >= 2 and av["empties"] == 0 and av["loops"] == 0 and av["join_growth_pct"] is not None and av["join_growth_pct"] < 15.0:
                cat = "PASS"
            elif av["net_edits_saved_vs_greedy"] <= 0:
                cat = "KILL (no edit gain)"
            else:
                cat = "FAIL (threshold not met)"
            L.append(f"- TDT-SAFE `{an}`: saved **{av['net_edits_saved_vs_greedy']}** net edits, joins {av['join_growth_pct']:+.2f}%, empties/loops {av['empties']}/{av['loops']} → **{cat}**.")
    L.append("")
    L.append("Recommendation is generated from the above gates; see `h15_tdt_beam.json` for all per-utt rows, joins logs, all diagnostic rules and metadata.")
    out_md = WORK / "h15_tdt_beam.md"
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[saved] {out_md}")
    return 0


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="H15 corrected TDT beam + TDT-SAFE duration logging (stored frames only).")
    p.add_argument("--run", required=True, choices=["greedy_safe", "parity", "beam", "whole_greedy_safe", "report"])
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--dataset", default="libri90", choices=["libri90", "whole117"])
    p.add_argument("--mode", default="semimarkov", choices=["semimarkov", "argmaxd"])
    p.add_argument("--beam-widths", default="2,4,8")
    p.add_argument("--topk", type=int, default=2)
    p.add_argument("--tau", type=float, default=1e-3)
    p.add_argument("--out", default="")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    rt = _load_runtime(Path(args.repo))
    tdt = rt["TDTDecoder"](threads=int(args.threads))
    print(f"[init] repo={args.repo} threads={args.threads} whisper_norm={type(rt['whisper_norm']).__name__} "
          f"metrics_fn={rt['metrics_fn'].__name__} init_s={time.perf_counter()-t0:.2f}", flush=True)
    if args.run == "greedy_safe":
        rc = stage_greedy_safe(rt, tdt, args)
    elif args.run == "parity":
        rc = stage_parity(rt, tdt, args)
    elif args.run == "beam":
        rc = stage_beam(rt, tdt, args)
    elif args.run == "whole_greedy_safe":
        rc = stage_whole_greedy_safe(rt, tdt, args)
    elif args.run == "report":
        rc = stage_report(rt, args)
    else:
        rc = 2
    print(f"[done] run={args.run} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
