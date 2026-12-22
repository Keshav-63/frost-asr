#!/usr/bin/env python3
"""Wave-13 H01 feature dump + onset-gate evaluation on cached running-norm mels (temp only).

Stage A (default): first-pass U24 zero-pad streaming over sample282_runmels via
wave12 HybridRunner primitives, logging per-chunk [chunk, ntok, core-frame mean
L2 norm]. Frozen H01 gate: r_t = norm_t / median(prev 2 chunk norms) < 0.85,
ntok_t <= max(2, 0.5*median prior ntok), >=5 prior tokens, chunks 3..9.

FIXES vs prepared draft:
 1. _run_chunk returns a SINGLE ChunkResult (not a list) -> log it directly.
 2. Collapse truth onset: base_rows.chunk_tokens in wave14_sample282_real_rows
    is the RESCUED timeline (final ct), NOT baseline pure. Truth fz is taken
    from rescue_events[0].first_zero (real running-norm path); onset=fz-1.
    Also record live first-zero from our own zero-pad ct for cross-check.
 3. TP headline = gate fires EXACTLY at onset; pm1 and any-fire reported too.

Stage B (--replay): replay 31 keys with onset trigger (onsets=fz-1,
rewind_back=1) configs mean_tailgate/2, mean_tailgate/rest, mean/2, plus a
z1 R2/rest/mean reference (max_rescues=1). FP spot replay (cap 8 FP utts,
mean_tailgate/2 at fire chunk) when --replay-fp.

No repo edits. threads=2. Run alone (one encoder session).
"""
from __future__ import annotations
import argparse, json, os, statistics, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Keshav suthar\Desktop\frost-asr")
TMP = Path(os.environ["LOCALAPPDATA"]) / "Temp" / "opencode"
WORK = TMP / "wave13_work"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TMP))  # wave14_rescue_sim.py lives in TMP root
sys.path.insert(0, str(TMP / "wave12"))
sys.path.insert(0, str(WORK))
import rewind_rescue_eval as rr  # noqa: E402
import wave14_rescue_sim as sim  # noqa: E402
from frost.stream import stateful_encoder as se  # noqa: E402
from frost.wer import _edit_distance  # noqa: E402

wn = rr.get_whisper_normalizer()


def edits_of(ref, hyp):
    r = wn(ref or "").split(); h = wn(hyp or "").split()
    return int(_edit_distance(r, h)), len(r)


class FeatureEncoder(sim.HookEncoder):
    """HookEncoder that logs per-chunk core-frame mean L2 norm immediately
    (frames may alias IOBinding buffers, so compute the scalar now)."""
    def __init__(self, *a, **kw):
        self.frame_log = []  # (chunk_idx, mean_norm, core)
        super().__init__(*a, **kw)

    def reset(self):
        self.frame_log = []
        return super().reset()

    def _run_chunk(self, T_expected=None):
        ch = super()._run_chunk(T_expected)  # single ChunkResult
        fr = np.asarray(ch.frames, dtype=np.float64)
        mn = float(np.linalg.norm(fr, axis=1).mean()) if fr.size and fr.ndim == 2 else 0.0
        self.frame_log.append((int(ch.chunk), mn, int(ch.core)))
        return ch


def build_runtime(threads=2):
    graph_opts = tuple(se.DEFAULT_GRAPH_OPTS) + ("conv_halo",)
    session = se.build_encoder_session(
        None, lookahead_q=16, threads=threads,
        cache_dir=str(TMP / "wave12" / "rewind_onnx_cache"),
        graph_opts=graph_opts, check=False)
    enc = FeatureEncoder(session, core_q=16, lookahead=24, left_cache=128,
                         cache_window=128, mask_mode="chunk_full",
                         hide_lookahead_keys=False, use_iobinding=True,
                         conv_halo="none")
    tdt_decoder = se.TDTDecoder(None, threads=threads)
    tdt = se.IncrementalTDT(tdt_decoder)
    return session, enc, tdt, tdt_decoder


def live_first_zero(chunk_tokens):
    """First chunk t with ntok==0 and >=3 prior tokens (trailing collapse ok)."""
    prior = 0
    for i, n in enumerate(chunk_tokens):
        if int(n) == 0 and prior >= 3:
            return i
        prior += int(n)
    return None


def event_first_zero(brow):
    evs = brow.get("rescue_events") or []
    if evs and isinstance(evs[0], dict) and evs[0].get("first_zero") is not None:
        return int(evs[0]["first_zero"])
    alert = brow.get("collapse_alert") or {}
    if isinstance(alert, dict) and alert.get("chunk") is not None:
        return int(alert["chunk"])
    return None


def gate_fires(feats, r_thresh=0.85, t_lo=3, t_hi=9, prev_norm_k=2):
    """Return list of firing chunk indices under the (parameterised) gate."""
    norms = [c["norm"] for c in feats]
    toks = [c["ntok"] for c in feats]
    out = []
    for t in range(t_lo, min(t_hi, len(toks) - 1) + 1):
        prior_toks = toks[:t]
        if sum(prior_toks) < 5:
            continue
        med = float(statistics.median(prior_toks))
        prev_norms = norms[max(0, t - prev_norm_k):t]
        if not prev_norms or statistics.median(prev_norms) <= 0:
            continue
        r_t = norms[t] / float(statistics.median(prev_norms))
        if r_t < r_thresh and toks[t] <= max(2.0, 0.5 * med):
            out.append(t)
    return out


def norm_ratio(feats, t):
    norms = [c["norm"] for c in feats]
    if t <= 0 or t >= len(norms):
        return None
    prev = norms[max(0, t - 2):t]
    if not prev or statistics.median(prev) <= 0:
        return None
    return norms[t] / float(statistics.median(prev))


def trailing_zero_run(ct):
    n = 0
    for x in reversed(ct):
        if int(x) == 0:
            n += 1
        else:
            break
    return n


def run_one(enc, tdt, cfg, trigger_mode, mel, key):
    runner = sim.HybridRunner(enc, tdt, cfg, trigger_mode=trigger_mode)
    res = runner.run(np.asarray(mel, dtype=np.float32), key=key)
    runner.finalize()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--replay", action="store_true", help="Stage B: 31-key onset replay + z1 ref")
    ap.add_argument("--replay-fp", action="store_true", help="also FP spot replay (cap 8)")
    ap.add_argument("--replay-only", action="store_true", help="skip Stage A dump; load json if present")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp-cap", type=int, default=8)
    args = ap.parse_args()

    t_start = time.time()
    items, z = rr.load_mels(str(TMP / "wave12" / "sample282_runmels.npz"),
                            str(TMP / "wave12" / "sample282_runmels_meta.json"))
    base_rows = {r["key"]: r for r in (json.loads(l) for l in
                   (TMP / "wave14_sample282_real_rows.jsonl").open(encoding="utf-8") if l.strip())}

    # Truth onsets for the 31 fallback keys (real-path rescue_events first_zero)
    truth = {}
    for it in items:
        brow = base_rows.get(it["key"], {})
        if brow.get("base_fallback"):
            fz = event_first_zero(brow)
            truth[it["key"]] = {"fz_event": fz, "onset_event": (fz - 1 if fz is not None else None),
                                "base_pure_edits_real": brow.get("base_pure_edits"),
                                "base_eff_edits_real": brow.get("base_eff_edits"),
                                "rescue_new_edits_real": brow.get("new_edits")}

    session, enc, tdt, _tdt_dec = build_runtime(args.threads)
    print(f"[runtime] ready elapsed={time.time()-t_start:.1f}s", flush=True)

    out_rows = []
    stage_items = items[:args.limit] if args.limit else items
    if not args.replay_only:
        cfg_off = rr.RescueConfig(trigger="off")
        runner = sim.HybridRunner(enc, tdt, cfg_off)
        for ii, it in enumerate(stage_items):
            key = it["key"]
            mel = z[f"mel_{it['mel_idx']}"]
            res = runner.run(np.asarray(mel, dtype=np.float32), key=key)
            ct = [int(x) for x in res["chunk_tokens"]]
            norms = {}
            for ci, mn, _core in enc.frame_log:
                norms.setdefault(ci, mn)
            feats = [{"chunk": i, "ntok": int(ct[i]), "norm": float(norms.get(i, 0.0))}
                     for i in range(len(ct))]
            for c in feats:
                c["r_t"] = norm_ratio(feats, c["chunk"])
            fires = gate_fires(feats)
            brow = base_rows.get(key, {})
            is_fallback = bool(brow.get("base_fallback"))
            ev_fz = event_first_zero(brow) if is_fallback else None
            onset = (ev_fz - 1) if ev_fz is not None else None
            live_fz = live_first_zero(ct)
            e_new, nref = edits_of(it.get("ref", ""), res["text"])
            row = {"key": key, "is_fallback": is_fallback, "onset_event": onset,
                   "fz_event": ev_fz, "live_fz": live_fz,
                   "live_onset": (live_fz - 1 if live_fz is not None else None),
                   "fires": fires, "fire_first": (fires[0] if fires else None),
                   "chunk_tokens": ct, "edits_pure_live": e_new, "nref": nref,
                   "base_pure_edits_real": brow.get("base_pure_edits"),
                   "base_eff_edits_real": brow.get("base_eff_edits"),
                   "rescue_new_edits_real": brow.get("new_edits"),
                   "trailing_zero_run_pure": trailing_zero_run(ct),
                   "hyp_pure_live": res["text"], "feats": feats}
            out_rows.append(row)
            if (ii + 1) % 20 == 0 or is_fallback:
                print(f"[{ii+1}/{len(stage_items)}] {key} fb={is_fallback} onset={onset} live_fz={live_fz} "
                      f"fires={fires} edits={e_new} elapsed={time.time()-t_start:.0f}s", flush=True)
        # Gate accounting (frozen)
        def tally(rows):
            tp = sum(1 for r in rows if r["is_fallback"] and r["onset_event"] is not None and r["onset_event"] in r["fires"])
            tp_pm1 = sum(1 for r in rows if r["is_fallback"] and r["onset_event"] is not None
                         and any(abs(f - r["onset_event"]) <= 1 for f in r["fires"]))
            tp_any = sum(1 for r in rows if r["is_fallback"] and r["fires"])
            fn = sum(1 for r in rows if r["is_fallback"]) - tp
            fp = sum(1 for r in rows if not r["is_fallback"] and r["fires"])
            tn = sum(1 for r in rows if not r["is_fallback"] and not r["fires"])
            return {"tp_exact": tp, "tp_pm1": tp_pm1, "tp_anyfire": tp_any, "fn_exact": fn,
                    "fp_utts": fp, "tn_utts": tn, "n_fallback": sum(1 for r in rows if r["is_fallback"]),
                    "n_nonfallback": sum(1 for r in rows if not r["is_fallback"]),
                    "fp_keys": [r["key"] for r in rows if not r["is_fallback"] and r["fires"]]}
        summary = {"n": len(out_rows), "gate_frozen": tally(out_rows),
                   "elapsed_s_stageA": round(time.time() - t_start, 1),
                   "truth": truth, "rows": out_rows}
        out = WORK / "h01_feature_dump.json"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        g = summary["gate_frozen"]
        print(f"[StageA] TPexact={g['tp_exact']} TPpm1={g['tp_pm1']} TPany={g['tp_anyfire']} "
              f"FNexact={g['fn_exact']} FP={g['fp_utts']} TN={g['tn_utts']} -> {out}", flush=True)
    else:
        prev = json.loads((WORK / "h01_feature_dump.json").read_text(encoding="utf-8"))
        out_rows = prev["rows"]
        print(f"[replay-only] loaded {len(out_rows)} rows", flush=True)

    if args.replay:
        replay_all(enc, tdt, items, z, truth, out_rows, fp_cap=args.fp_cap,
                   do_fp=args.replay_fp, t_start=t_start)
    total = round(time.time() - t_start, 1)
    print(f"[done] total_elapsed={total}s", flush=True)


def replay_all(enc, tdt, items, z, truth, stage_rows, fp_cap=8, do_fp=False, t_start=None):
    items_by_key = {it["key"]: it for it in items}
    stage_by_key = {r["key"]: r for r in stage_rows}
    keys31 = [r["key"] for r in stage_rows if r["is_fallback"]] or list(truth.keys())
    onsets = {k: int(v["onset_event"]) for k, v in truth.items() if v["onset_event"] is not None}
    configs = [
        ("onset_tg2", dict(trigger="onset", onsets=onsets, rewind_back=1,
                           quarantine_mode="mean_tailgate", quarantine_chunks=2,
                           max_rescues=1, snapshot_keep=6), "onset"),
        ("onset_tg_rest", dict(trigger="onset", onsets=onsets, rewind_back=1,
                               quarantine_mode="mean_tailgate", quarantine_chunks=None,
                               max_rescues=1, snapshot_keep=6), "onset"),
        ("onset_mean2", dict(trigger="onset", onsets=onsets, rewind_back=1,
                             quarantine_mode="mean", quarantine_chunks=2,
                             max_rescues=1, snapshot_keep=6), "onset"),
        ("z1_R2_rest_mean", dict(trigger="z1", rewind_back=2,
                                 quarantine_mode="mean", quarantine_chunks=None,
                                 max_rescues=1, snapshot_keep=6), "z1"),
    ]
    for name, kw, tmode in configs:
        total_e = total_w = 0; rows = []
        n_rescued_val = n_rescued_strict = n_collapsed = 0
        for key in keys31:
            it = items_by_key[key]
            cfg = rr.RescueConfig(**kw)
            res = run_one(enc, tdt, cfg, tmode, z[f"mel_{it['mel_idx']}"], key)
            e, w = edits_of(it.get("ref", ""), res["text"])
            ct = [int(x) for x in res["chunk_tokens"]]
            tzr = trailing_zero_run(ct)
            tr, zk2 = rr.collapse_flags(ct, None)
            rescued_val = bool(tzr < 2)          # wave14 finish-validation analogue
            rescued_strict = bool(tzr == 0)
            collapsed = bool(tr or zk2)
            total_e += e; total_w += w
            n_rescued_val += int(rescued_val); n_rescued_strict += int(rescued_strict)
            n_collapsed += int(collapsed)
            srow = stage_by_key.get(key, {})
            rows.append({"key": key, "onset": onsets.get(key), "edits": e, "nref": w,
                         "chunk_tokens": ct, "trailing_zero_run": tzr,
                         "collapse_trailing": bool(tr), "collapse_zk2": bool(zk2),
                         "rescued_val": rescued_val, "rescued_strict": rescued_strict,
                         "triggered": bool(res["events"]), "n_events": len(res["events"]),
                         "events": [{"source": ev.get("source"), "alert": ev.get("alert_chunk"),
                                     "fz": ev.get("first_zero"), "rewind_to": ev.get("rewind_to"),
                                     "q_until": ev.get("quarantine_until")} for ev in res["events"]],
                         "edits_pure_live": srow.get("edits_pure_live"),
                         "base_eff_edits_real": srow.get("base_eff_edits_real"),
                         "rescue_new_edits_real": srow.get("rescue_new_edits_real"),
                         "hyp": res["text"]})
            print(f"[replay {name}] {key} edits={e} tzr={tzr} coll={collapsed} trig={bool(res['events'])} "
                  f"elapsed={time.time()-t_start:.0f}s" if t_start else
                  f"[replay {name}] {key} edits={e} tzr={tzr} coll={collapsed}", flush=True)
        summ = {"config": name, "mode": kw["quarantine_mode"], "quarantine_chunks": kw["quarantine_chunks"],
                "trigger_mode": tmode, "rewind_back": kw["rewind_back"],
                "total_edits": total_e, "total_words": total_w,
                "n_rescued_val(tzr<2)": n_rescued_val, "n_rescued_strict(tzr=0)": n_rescued_strict,
                "n_collapsed_flags": n_collapsed, "rows": rows}
        out = WORK / f"h01_replay_{name}.json"
        out.write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[replay {name}] total={total_e}/{total_w} rescued_val={n_rescued_val}/31 "
              f"strict={n_rescued_strict}/31 collapsed={n_collapsed} -> {out}", flush=True)

    if do_fp:
        fp_rows = [r for r in stage_rows if not r["is_fallback"] and r["fires"]][:fp_cap]
        rows = []
        for r in fp_rows:
            key = r["key"]; it = items_by_key[key]
            fire = int(r["fire_first"]) if r["fire_first"] is not None else int(r["fires"][0])
            cfg = rr.RescueConfig(trigger="onset", onsets={key: fire}, rewind_back=1,
                                  quarantine_mode="mean_tailgate", quarantine_chunks=2,
                                  max_rescues=1, snapshot_keep=6)
            res = run_one(enc, tdt, cfg, "onset", z[f"mel_{it['mel_idx']}"], key)
            e, w = edits_of(it.get("ref", ""), res["text"])
            rows.append({"key": key, "fire": fire, "edits_replay": e,
                         "edits_pure_live": r["edits_pure_live"], "delta_edits": e - int(r["edits_pure_live"]),
                         "chunk_tokens_replay": [int(x) for x in res["chunk_tokens"]],
                         "chunk_tokens_pure": r["chunk_tokens"]})
            print(f"[FP-replay] {key} fire={fire} pure={r['edits_pure_live']} replay={e} "
                  f"delta={e-int(r['edits_pure_live']):+d}", flush=True)
        out = WORK / "h01_replay_fp.json"
        (WORK / "h01_replay_fp.json").write_text(
            json.dumps({"n_fp_total": sum(1 for r in stage_rows if not r["is_fallback"] and r["fires"]),
                        "n_replayed": len(rows), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[FP-replay] -> {out}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
