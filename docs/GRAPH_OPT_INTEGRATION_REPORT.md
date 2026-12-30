# Integration of Bit-Exact Graph Optimizations into `frost.stream.stateful_encoder`

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Implements the combined bit-exact graph optimizations from `docs/GRAPH_OPTIMIZATION_REPORT.md` in
the repo module and makes them the default for U24 / U16 stateful encoder sessions.

## Files changed

| File | Change |
|---|---|
| `frost/stream/stateful_encoder.py` | `graph_opts` option (default `DEFAULT_GRAPH_OPTS = ("linpos_cache", "dw_exact", "nomask")`) on `build_patched_model` / `build_patched_encoder_bytes` / `build_encoder_session` / `StatefulParakeetSession.from_pretrained`; graph transforms `_apply_linpos_cache`, `_apply_dw_exact`, `_apply_nomask` + `_prune_dead`/`_topo_sort`; `LinPosCache` (bounded pinned ramp/steady + 2-entry tail LRU) + `_build_linpos_prefix_model`; `single_shot_encode` and `StatefulParakeetEncoder` support 101-input graphs (24 `linear_pos_k` feeds, cache-miss time in `enc_s` / `linpos_prefix_s`); `nomask` validity guard; cache filename keyed by `graph_opts` + companion `*.linpos.npz`; ONNX checker moved to serialized bytes (lower startup peak) |
| `tests/test_stateful_encoder.py` | shared `_ModelTestBase`; new tests: default opts/session tags/101 inputs, `LinPosCache` T_total coverage/shapes/pin+LRU policy/range guard, `nomask` guard + compatible configs, linpos cache hits in streaming; unbounded-cache / masked-config test moved to `TestStatefulEncoderMaskedGraph` (session `graph_opts=("linpos_cache","dw_exact")`); 95 → 99 tests |
| `docs/GRAPH_OPT_INTEGRATION_REPORT.md` | this report |

No CLI / live-server API changes were needed (they call `from_pretrained` / `build_encoder_session` and get
the optimized session by default). Bounded-KV graph output is **not** enabled (prototyped earlier: bit-exact
but +10–14 ms/chunk slower).

## Default graph (`graph_opts=DEFAULT_GRAPH_OPTS`)

* `linpos_cache`: 24 extra graph inputs `linear_pos_k [1, 2*T_total-1, 1024]` replace `/pos_enc` slice + DQL +
  24× `MatMulInteger/Cast/Mul`; values computed once per `T_total` by a tiny prefix ORT session and cached.
  Graph becomes **101 inputs / 74 outputs**, **5579 nodes**, **586.7 MB** serialized bytes (was 652.2 MB;
  pos buffer + 24 projection weights pruned).
* `dw_exact`: depthwise `ConvInteger(group=1024, kernel=9)` → exact integer-semantics float `Conv`
  (`Cast(x_q)-zp`, integer-float weights, same scale/bias ops; integer sums < 2²⁴ are exact in fp32).
* `nomask`: self-attention mask `Where/Where_1/Cast_1/Cast_2` removed (identity when `attn_mask` is all-False).
* `LinPosCache`: pinned `T_total = 40 + k*16` (`{40,56,…,168}` for Q=16/A=24; set by the encoder from
  `core_q + lookahead`) = 9 entries ≤ 183 MB + tail LRU(2) ≤ 66 MB. Lazy compute: miss ≈ 33–51 ms once at
  T=168, 8–16 ms at T=40; included in `ChunkResult.enc_s` and accumulated in `encoder.linpos_prefix_s`.
  No startup prewarm (first steady chunk pays ~35 ms once; 0 ms afterwards).
* `single_shot_encode` feeds the cached projection for `T_total = T_new` (whole-file fallback keeps working,
  including long utterances; new `T_total` costs one prefix run, same as the baseline in-graph cost).

## Verification (under shared `heavy_eval.lock`, threads=2, current machine)

**Tests.** `python -m pytest tests -q` → **99 passed in 39.8 s** (95 existing + 4 new; includes golden
single-shot bit-exactness on the default optimized session, streaming U24/U16, incremental==batch TDT,
unbounded/sliced KV parity on the masked-graph session, fallback replacement, linpos cache policy).

**Direct encoder parity** (`Temp/opencode/graph_opt/integration_verify_parity.json`):
* baseline session (`graph_opts=None`, 77 in / 74 out) and default optimized session (101 in / 74 out):
  **SHA-256 identical on all 74 outputs on 15/15 chunk geometries** (steady T=168, ramp T=40…152, E=24/past=128,
  partial-tail chunks, core<Q; compared against both fresh baseline and stored reference hashes).
* single-shot: 2 s golden bit-exact vs original `encoder.int8.onnx` golden (pytest); 18 s wav (226 frames,
  T_new=226) `single_shot_encode` **bit-exact** vs baseline `graph_opts=None` (sha c46f2f3be66e02af).
* cache after 15 geometries + single-shot: pinned `[40,56,72,88,104,120,136,152,168]`, tail `[135,226]`,
  **253.9 MB**.

**Steady-chunk A/B** (`integration_timing_mem.json`, E=40/past=128/T_total=168, n=15, warm cache):
baseline 346.2 mean / 356.4 med / 290.9 min / 396.1 p95 ms → optimized **224.2 mean / 236.6 med / 180.7 min /
255.0 p95 ms** = **−122 ms (−35.2 %, 1.54×)** in that window (an earlier block: 339.1 → 223.1 ms, −34 %).

**End-to-end streaming** (utterance-normalized mel, live-cadence `feed_mel`, incremental greedy TDT,
`ls_lib.run_stream_utt`, real module `build_encoder_session` → `StatefulParakeetSession`; baseline and
optimized run sequentially in adjacent windows; host load caveat applies):

| Set | Session | enc RTF | e2e RTF | chunk ms mean / p50 / p95 / max | py ms | Transcripts vs committed U24 |
|---|---|---|---|---|---|---|
| Libri 60+30 (90 utts, 626.8 s, 536 chunks) | baseline (`graph_opts=None`) | 0.2547 | 0.2650 | 297.9 / 305.3 / 452.3 / 1524.2 | 5.49 | 90/90 identical (WER/CER clean 2.63/1.10, other 3.13/1.08) |
| | **default optimized** | **0.1716** | **0.1799** | **200.6 / 212.6 / 284.0 / 400.3** | 3.93 | **90/90 identical**, 0 token-count diffs, WER/CER identical |
| Long-27 (27 clips, 421.7 s, 341 chunks) | baseline (`graph_opts=None`) | 0.2472 | 0.2577 | 305.7 / 314.2 / 385.5 / 474.4 | 7.46 | 27/27 identical |
| | **default optimized** | **0.1842** | **0.1933** | **227.8 / 231.5 / 280.0 / 382.8** | 5.85 | **27/27 identical**, 0 token-count diffs |

* Libri 60+30: enc RTF −0.0831 (**−32.6 %**), e2e RTF −32.1 %, chunk mean −97.3 ms (−32.6 %), p95 −37.2 %.
  Prefix misses 113 / 536 chunks, 3.53 s total (6.6 ms/chunk amortized, included in RTF), cache 216.8 MB.
* Long-27: enc RTF −0.0630 (**−25.5 %**), e2e RTF −25.0 %, chunk mean −77.9 ms (−25.5 %), p95 −27.4 %.
  Prefix misses 58 / 341 chunks, 2.46 s total (7.2 ms/chunk amortized), cache 240.4 MB.
* Earlier quieter-window runs of the same graph gave enc RTF 0.218 → 0.156 (Libri 60+30) and 0.255 → 0.168
  (long-27); absolute numbers move with host load, relative saving is consistently ~25–34 %.

**CLI smoke** (`experiments/stateful_stream_cli.py smoke3s.wav --no-realtime`):
* transcript **identical**: `This one brand is finally fixing the biggest TV problem.`
* load 8.4 s (baseline 9.0 s); feed wall 0.58 s (baseline 0.77 s); enc RTF 0.1619 (baseline 0.2234),
  e2e RTF 0.1689 (baseline 0.2309).

**Live server smoke** (`experiments/stateful_live_server.py --port 8799 --threads 2`):
* engine ready in 8.2 s (log), server RSS 2037 MB after load, 2044 MB after session; `GET /` 200 (16.5 KB page);
* `POST /api/start {"config":"U16"}` → **400** experimental/unreliable rejection (unchanged);
* `POST /api/start {"config":"U24"}` → 200; 3.1 s audio via `/api/audio` + `/api/stop` → final text identical
  (`This one brand is finally fixing the biggest TV problem.`), 3 commits, 19 tokens, enc RTF 0.142
  (ramp chunks only), `chunk_ms_mean` 152.0, p95 250.6.

## Startup time & memory (8 GB machine)

* `build_encoder_session` default: **6.5–8.0 s** quiet (linear_pos prefix session build ~0.44 s, included);
  baseline `graph_opts=None` 5.1–6.5 s. Under host load both were 8–12 s.
* Fresh-process trace: peak working set **2550 MB transient** during `m.SerializeToString()` (model proto +
  serialized bytes; checker now runs on bytes after releasing the proto to avoid a second ~590 MB copy);
  RSS after session creation **1976–2014 MB**; after filling pinned + tail cache and streaming 18 s:
  **RSS 2350–2361 MB** (cache 237 MB: pinned 183 MB + 2 tails).
* Prefix ORT session adds ~70–100 MB (25 MB weights + 41 MB pos buffer + overhead).
* Steady RSS with full cache ~2.36 GB, peak ~2.55 GB transient — within the ~2.5 GB target (transiently
  +50 MB above), leaving >0.8 GB available RAM on this 8 GB box while running (no other heavy process).

## Caveats / limitations

1. **`nomask` validity**: only exact when `attn_mask` is all-False for every chunk — `chunk_full`,
   `hide_lookahead_keys=False`, and either `left_cache` unlimited or effective `cache_window <= left_cache`
   (U24/U16: L=W=128). `StatefulParakeetEncoder` raises `ValueError` for sliding, `hide_lookahead_keys=True`,
   or unbounded cache with finite L; rebuild the session with `graph_opts=("linpos_cache","dw_exact")` (masked
   graph, 101 inputs) or `graph_opts=None` (77-input reference) for those configs.
2. **`T_total` limit**: `LinPosCache` supports `T_total = 1…5000` (the encoder's 9999-row relative-position
   buffer extent, same as baseline); out-of-range raises `ValueError`.
3. **Lazy prefix compute**: a cache miss for a new `T_total` adds ~35 ms once (T=168; 8–16 ms for small T) to
   that chunk's `enc_s`; subsequent chunks/utterances with the same `T_total` hit the cache. No startup
   prewarm (call `session._frost_linpos_cache.get(168)` after session creation if a deterministic first-chunk
   time is wanted).
4. **Memory**: pinned 9 ramp/steady entries ≤ 183 MB + tail LRU(2) ≤ 66 MB ≈ 217–254 MB per process plus the
   prefix session (~70–100 MB); on 8 GB machines keep one encoder session per process as before. Tail LRU
   depth is configurable on `LinPosCache` (`max_tail_entries`), not exposed on `build_encoder_session`.
5. **Disk cache (`cache_dir`)**: filename now includes a hash of `graph_opts`; for `linpos_cache` a companion
   `*.linpos.npz` (~66 MB) is written/loaded next to the cached ONNX bytes; if missing on a cache hit, params
   are extracted from the raw encoder ONNX (~2 s, 610 MB transient). This disk-cache path was not exercised on
   this machine because free disk was < 0.5 GB (needs ~0.65 GB); in-memory build path is fully verified.
6. **Sessions built manually via `create_ort_session(build_patched_encoder_bytes(...))`** have no attached
   `LinPosCache`: `StatefulParakeetEncoder` / `single_shot_encode` raise an explicit `RuntimeError` telling you
   to use `build_encoder_session` (or attach a `LinPosCache` as `sess._frost_linpos_cache`), or rebuild with
   `graph_opts=None`. `build_encoder_session` raises an explicit `RuntimeError` if the prefix model/session
   cannot be built (no silent fallback to the reference graph).
7. **U16**: still legacy/experimental/unreliable and rejected by the live server; it runs on the default
   optimized graph only in tests (the encoder re-pins the cache to `32 + k*16` for A=16).
8. **Not changed**: Python-side KV slice copy (`~1.8–4.3 ms/chunk`) and full-T_total KV outputs remain;
   bounded-KV output was slower in ORT and is not enabled. Blocking FFN `DynamicQuantizeMatMul` is now the
   main compute cost.

## How to disable / customize `graph_opts`

Any of `build_patched_model`, `build_patched_encoder_bytes`, `build_encoder_session`,
`StatefulParakeetSession.from_pretrained` accept `graph_opts=`:

* `graph_opts=None` / `False` / `()` / `"none"` / `"baseline"` → plain **77-input / 74-output** reference graph
  (no linpos cache session, no nomask guard, no prefix compute; slower).
* `graph_opts=("linpos_cache", "dw_exact")` → optimized graph **without** `nomask` (mask Where/Cast kept;
  required for sliding / `hide_lookahead_keys=True` / unbounded-KV-with-finite-L configs).
* `graph_opts="default"` / `True` / `"all"` / `"exact"` → `DEFAULT_GRAPH_OPTS`.
* Subsets / strings: `("dw_exact",)`, `"linpos_cache+dw_exact+nomask"`; aliases `linpos`, `dw`,
  `dw:exact_intconv`, `nomask`; unknown names raise `ValueError`.
* CLI / live server need no flags (they use the default); to run them against the reference graph, edit the
  call site to pass `graph_opts=None` (or call `StatefulParakeetSession.from_pretrained(..., graph_opts=None)`).
