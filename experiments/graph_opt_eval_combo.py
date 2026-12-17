"""End-to-end streaming eval (Libri 60+30 / long-27): baseline U24 vs bit-exact graph combo.

Uses frost.stream.stateful_encoder sessions/TDT + latency_sweep/ls_lib data & harness helpers.
Run: python eval_combo.py libri90 baseline,combo   |  python eval_combo.py long baseline,combo
"""
import json, gc, io, os, sys, time, traceback
from pathlib import Path
import numpy as np
import gopt_lib as G

sys.path.insert(0, str(G.TMP / "latency_sweep"))
import ls_lib as ls
from frost.stream import stateful_encoder as se

OUT = G.GOPT / "eval_combo.json"
LOG = G.GOPT / "eval_combo.log"
NL = se.NL


class VariantEncoder(se.StatefulParakeetEncoder):
    """StatefulParakeetEncoder driving a variant graph (linpos inputs / nomask / kv bounded outputs)."""

    def __init__(self, session, *, use_linpos=False, use_kv=False, cache=None,
                 core_q=16, lookahead=24, left_cache=128, cache_window=128,
                 mask_mode="chunk_full", hide_lookahead_keys=False):
        # replicate parent __init__ without the 77-in/74-out count assertion
        self.session = session
        self.in_names = [i.name for i in session.get_inputs()]
        self.out_names = [o.name for o in session.get_outputs()]
        self.core_q = int(core_q); self.lookahead = int(lookahead)
        self.left_cache = None if left_cache is None else int(left_cache)
        cache_window = int(cache_window)
        if self.left_cache is not None and self.left_cache >= 0:
            cache_window = max(cache_window, self.left_cache)
        self.cache_window = cache_window
        self.mask_mode = mask_mode; self.hide_lookahead_keys = bool(hide_lookahead_keys)
        self.use_linpos = bool(use_linpos); self.use_kv = bool(use_kv); self.cache = cache
        self.kv_ms = 0.0; self.kv_calls = 0; self.prefix_ms = 0.0
        self.reset()

    def reset(self):
        super().reset()
        self.kv_ms = 0.0; self.kv_calls = 0; self.prefix_ms = 0.0

    def _run_chunk(self, T_expected):
        from frost.frontend.sherpa_mel import N_FFT
        emitted_before = self.cache_len
        pos_core = se.SUBSAMPLE * emitted_before
        if emitted_before == 0:
            start_mel, sub_start = 0, 0
        else:
            start_mel, sub_start = pos_core - se.SUBSAMPLE, 1
        end_mel = min(self.n_mel, pos_core + se.SUBSAMPLE * (self.core_q + self.lookahead))
        a = start_mel - self._mel_start; b = end_mel - self._mel_start
        if a < 0 or b > self._mel.shape[1] or b <= a:
            raise RuntimeError("mel buffer error")
        window = np.ascontiguousarray(self._mel[:, a:b])
        E = int(np.ceil(window.shape[1] / float(se.SUBSAMPLE))) - sub_start
        if T_expected is None:
            core = min(self.core_q, E)
        else:
            core = min(self.core_q, E, T_expected - emitted_before)
        if E <= 0 or core <= 0:
            raise RuntimeError("invalid chunk geometry")
        past_len = self.past_len; T_total = past_len + E
        mask = se.make_attn_mask(E, past_len, self.left_cache, self.mask_mode)
        feeds = {
            "audio_signal": np.ascontiguousarray(window[None].astype(np.float32)),
            "length": np.array([window.shape[1]], dtype=np.int64),
            "sub_start": np.array([sub_start], dtype=np.int64),
            "attn_mask": mask,
            "cache_len": np.array(past_len, dtype=np.int64),
        }
        feeds.update(self._conv_state); feeds.update(self._past_key); feeds.update(self._past_value)
        prefix_s = 0.0
        if self.use_linpos:
            lpo = self.cache.get(T_total)
            prefix_s = self.cache.last_compute_s
            for k in range(NL): feeds[f"linear_pos_{k}"] = lpo[k]
        if self.use_kv:
            feeds["core_keep"] = np.array(core, dtype=np.int64)
        t0 = time.perf_counter()
        outs = self.session.run(None, feeds)
        enc_s = time.perf_counter() - t0 + prefix_s
        self.prefix_ms += prefix_s * 1000.0
        d = dict(zip(self.out_names, outs))
        out = d["outputs"]
        if out.shape != (1, se.ENC_DIM, E): raise RuntimeError(f"outputs shape {out.shape} E={E}")
        if int(d["encoded_lengths"][0]) != E: raise RuntimeError("encoded_lengths mismatch")
        frames = np.ascontiguousarray(out[0, :, :core].T)
        emitted_after = emitted_before + core
        keep = past_len + core
        if self.cache_window is not None and keep > self.cache_window: keep = self.cache_window
        lo = past_len + core - keep; hi = past_len + core
        t_kv = time.perf_counter()
        for k in range(NL):
            csn = d[f"conv_state_next_{k}"]
            if csn.shape == (1, se.ENC_DIM, 4):
                self._conv_state[f"conv_state_{k}"] = csn
            else:
                if not (csn.ndim == 3 and csn.shape[0] == 1 and csn.shape[1] == se.ENC_DIM):
                    raise RuntimeError(f"conv_state_next shape {csn.shape}")
                if T_expected is None or emitted_after != T_expected:
                    raise RuntimeError(f"short conv_state_next outside final tail chunk")
            pk = d[f"present_key_{k}"]; pv = d[f"present_value_{k}"]
            if self.use_kv:
                if pk.shape != (1, 8, 128, keep) or pv.shape != (1, 8, keep, 128):
                    raise RuntimeError(f"bounded KV shape {pk.shape}/{pv.shape}, expected keep={keep}")
                self._past_key[f"past_key_{k}"] = pk
                self._past_value[f"past_value_{k}"] = pv
            else:
                if pk.shape != (1, 8, 128, T_total) or pv.shape != (1, 8, T_total, 128):
                    raise RuntimeError(f"present KV shape {pk.shape}/{pv.shape}, expected T_total={T_total}")
                self._past_key[f"past_key_{k}"] = np.ascontiguousarray(pk[:, :, :, lo:hi])
                self._past_value[f"past_value_{k}"] = np.ascontiguousarray(pv[:, :, lo:hi, :])
        self.kv_ms += (time.perf_counter() - t_kv) * 1000.0
        self.kv_calls += 1
        audio_ready_s = ((end_mel - 1) * se.MEL_HOP + N_FFT // 2) / float(se.SAMPLE_RATE)
        rec = se.ChunkResult(
            chunk=self.n_chunks, frames=frames, core=core, T_new=E, sub_start=sub_start,
            cache_len_before=past_len, cache_len_after=keep, pos_core=pos_core, T_total=T_total,
            window_start_mel=start_mel, window_end_mel=end_mel, window_mel=int(window.shape[1]),
            audio_ready_s=audio_ready_s, masked_frac=float(mask.mean()), enc_s=enc_s,
            emitted_before=emitted_before, emitted_after=emitted_after)
        self.n_chunks += 1; self.cache_len = emitted_after; self.past_len = keep
        new_start = se.SUBSAMPLE * emitted_after - se.SUBSAMPLE
        drop = new_start - self._mel_start
        if drop > 0:
            self._mel = np.ascontiguousarray(self._mel[:, drop:]); self._mel_start = new_start
        if self._mel.shape[1] >= se.SUBSAMPLE:
            self._cache8 = np.ascontiguousarray(self._mel[:, :se.SUBSAMPLE].copy())
        else:
            self._cache8 = np.zeros((se.N_MELS, se.SUBSAMPLE), dtype=np.float32)
            if self._mel.shape[1]:
                self._cache8[:, se.SUBSAMPLE - self._mel.shape[1]:] = self._mel
        del feeds, outs, d
        return rec


def eval_items(st, items, cfg, name, log_fn, collect=False):
    out = []
    for i, it in enumerate(items):
        rec = ls.run_stream_utt(st, it["mel"], int(cfg["Q"]), int(cfg["A"]), raw=it.get("raw") if collect else None)
        for k in ("set", "idx", "ref", "dur_s"):
            rec[k] = it[k]
        if "key" in it: rec["key"] = it["key"]
        if "group" in it: rec["group"] = it["group"]
        from frost.wer import wer, cer
        rec["wer"] = round(wer(it["ref"], rec["hyp"]), 4); rec["cer"] = round(cer(it["ref"], rec["hyp"]), 4)
        out.append(rec)
        if (i + 1) % 10 == 0 or i == 0:
            log_fn(f"  {name} [{i+1}/{len(items)}] {it.get('key', it['set'] + ':' + str(it['idx']))} chunks={rec['n_chunks']} "
                   f"enc_s={rec['enc_s']:.2f} py_s={rec['py_s']:.2f} wer={rec['wer']:.3f}")
    return out


def cmp_hyps(utts, ref_utts, keyfn):
    refmap = {keyfn(u): u for u in ref_utts}
    n_diff = 0; n = 0; examples = []
    for u in utts:
        k = keyfn(u); b = refmap.get(k)
        if b is None: continue
        n += 1
        if u["hyp"] != b["hyp"]:
            n_diff += 1
            if len(examples) < 3: examples.append({"key": k, "ref_hyp": b["hyp"][:120], "hyp": u["hyp"][:120]})
    return {"n": n, "n_diff": n_diff, "examples": examples}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "libri90"
    wanted = sys.argv[2].split(",") if len(sys.argv) > 2 else ["baseline", "combo"]
    LOG.write_text("", encoding="utf-8")
    def log(m): G.log(m, LOG)
    rec = {"mode": mode, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "configs": {}}
    def save(): OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")

    # load stored reference (latency_sweep U24 baseline)
    rp = G.TMP / "latency_sweep" / ("libri90_results.json" if mode == "libri90" else "long_results.json")
    stored = json.load(io.open(rp, encoding="utf-8"))["configs"]["U24_baseline"]["utts"]

    lock = G.HeavyLock(); lock.acquire()
    try:
        paths = se.resolve_model_paths()
        log(f"loading {mode} items ...")
        items = ls.load_libri90_items() if mode == "libri90" else ls.load_long_items()
        cfg = {"Q": 16, "A": 24}
        keyfn = (lambda u: f"{u['set']}:{u['idx']}") if mode == "libri90" else (lambda u: u["key"])
        cache = None
        for cname in wanted:
            rv = {}
            try:
                if cname == "baseline":
                    tb = time.perf_counter()
                    sess = se.build_encoder_session(paths.encoder, lookahead_q=16, threads=2, arena=True, cache_dir=None, verbose=False)
                    rv["build_session_s"] = round(time.perf_counter() - tb, 2)
                    enc = se.StatefulParakeetEncoder(sess, core_q=16, lookahead=24, left_cache=128, cache_window=128)
                    use_kv = False
                else:
                    tr = ["linpos", "nomask", "dw:exact_intconv"] + (["kv"] if cname == "combo_kv" else [])
                    b, info = G.build_model_bytes(tr)
                    sess, cs = G.make_session(b); del b; gc.collect()
                    rv["info"] = info; rv["session_create_s"] = cs
                    if "linpos" in tr:
                        if cache is None:
                            m = se.build_patched_model(lookahead_q=16, verbose=False, check=False)
                            buf, params = G.extract_linpos_params(m); del m; gc.collect()
                            pm = G.build_linpos_prefix_model(buf, params); del buf, params; gc.collect()
                            cache = G.LinPosCache(pm.SerializeToString(), max_tail_entries=2); del pm; gc.collect()
                    enc = VariantEncoder(sess, use_linpos=("linpos" in tr), use_kv=("kv" in tr), cache=cache,
                                         core_q=16, lookahead=24, left_cache=128, cache_window=128)
                    use_kv = "kv" in tr
                tdt = se.TDTDecoder(paths.model_dir, threads=2)
                st = se.StatefulParakeetSession(enc, tdt, normalizer="utterance")
                log(f"=== eval {cname} ({mode}, {len(items)} items) session_create={rv.get('session_create_s', rv.get('build_session_s'))}s")
                t0 = time.perf_counter()
                utts = eval_items(st, items, cfg, cname, log, collect=False)
                rv["eval_s"] = round(time.perf_counter() - t0, 1)
                rv["summary"] = {k: ls.summarize_utts([u for u in utts if (u.get("group") == k if k in ("known7", "out_clean", "out_other") else u["set"] == k)], cfg) for k in (("test-clean", "test-other") if mode == "libri90" else ("known7", "out_clean", "out_other"))}
                rv["vs_stored_u24"] = cmp_hyps(utts, stored, keyfn)
                if cache is not None:
                    rv["linpos_prefix_compute_ms_total"] = round(sum(cache.compute_ms.values()), 1)
                    rv["linpos_prefix_compute_count"] = dict(cache.compute_count)
                    rv["linpos_prefix_compute_ms"] = dict(cache.compute_ms)
                    rv["linpos_cache_entries"] = cache.entries()
                    rv["linpos_cache_pinned"] = sorted(cache.pinned.keys())
                    rv["linpos_cache_bytes_mb"] = round(cache.cache_bytes() / 1e6, 1)
                    rv["linpos_cache_hits_misses"] = [cache.hits, cache.misses]
                    rv["linpos_cache_evictions"] = cache.evictions
                if isinstance(enc, VariantEncoder):
                    rv["kv_ms_per_chunk"] = round(enc.kv_ms / max(1, enc.kv_calls), 3)
                    rv["prefix_ms_per_chunk"] = round(enc.prefix_ms / max(1, enc.kv_calls), 3)
                rv["utts"] = utts
                sm_all = ls.summarize_utts(utts, cfg)
                rv["summary"]["all"] = sm_all
                log(f">>> {cname}: n_diff_vs_stored={rv['vs_stored_u24']['n_diff']}/{rv['vs_stored_u24']['n']} "
                    f"enc_s={sm_all['enc_s']} enc_rtf={sm_all['enc_rtf']} chunk_ms mean/p50/p95={sm_all['enc_ms']['mean']}/{sm_all['enc_ms']['p50']}/{sm_all['enc_ms']['p95']} "
                    f"py_ms={sm_all['py_ms']['mean']} n_chunks={sm_all['n_chunks']} kv_ms={rv.get('kv_ms_per_chunk')} prefix_ms={rv.get('prefix_ms_per_chunk')}"
                    f" e2e_rtf={sm_all['e2e_rtf']} wall_rtf={sm_all['wall_rtf']}")
                for k, s in rv["summary"].items():
                    log(f"    {k}: n={s['n']} wer={s['wer']} cer={s['cer']} enc_rtf={s['enc_rtf']} chunk_ms={s['enc_ms']['mean']} p95={s['enc_ms']['p95']}")
                del st, enc, sess, tdt, utts; gc.collect()
            except Exception as e:
                rv["error"] = str(e); rv["trace"] = traceback.format_exc()[-2000:]
                log(f"{cname} FAILED: {e}\n{rv['trace']}")
            rec["configs"][cname] = rv; save()
        if cache is not None:
            rec["linpos_prefix_compute_ms"] = dict(cache.compute_ms)
        rec["done"] = time.strftime("%H:%M:%S"); save()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
