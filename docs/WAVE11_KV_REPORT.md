# Wave-11 KV-cache / state representation compression and memory/startup optimization (temp-only)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-19 · **Scope:** temp-only research, no repo edits. All artifacts in `%LOCALAPPDATA%\Temp\opencode\wave11_kv\` (`REPORT.md`, `summary.json` + per-experiment JSONs). Heavy ORT ran under the shared `heavy_eval.lock` (mkdir, 5 s poll, 5 s heartbeat, stale 15 min), `threads=2`, one encoder session at a time; model graphs built in memory; disk-cache tests wrote 653 MB temporarily and the cache was deleted afterwards. Box: Intel i3-1115G4 (2C/4T), 8 GB RAM, Windows 11, Python 3.11, onnxruntime 1.22.0 CPU EP, onnx 1.23.2.

## 0. TL;DR

- **Steady RSS 2.475 GB (trace; 2.36 GB in prior report) is dominated by model loading, not KV.** Main patched ORT session + runtime/retained heap **1.894 GB**, LinPos prefix session **94 MB**, TDT **19 MB**, LinPosCache **240 MB**, IOBinding output buffers **128 MB**, Python KV past **25 MB**, arena/temp **~76 MB**.
- **Startup and transient memory have a large zero-accuracy fix:** building the patched model in memory peaks at **3.5–3.8 GB** (protobuf `ModelProto` 2.64 GB + 587 MB serialized bytes) and takes **~8 s**. Caching the patched ONNX (586.5 MB) + LinPos params npz (66.1 MB) = **652.7 MB** and **loading the ONNX directly by path into ORT** cuts startup to **2.99–3.33 s**, build peak to **1.49 GB** (post-stream peak **1.87 GB**), post-build RSS to **1.389 GB**, and steady RSS after full cache to **1.846 GB (no TDT; ~1.865 GB with TDT)** vs 2.475 GB — while verified exact U24 on `test-clean:0`. The repo's existing `cache_dir` loader (which still `read_bytes()`) already cuts startup to 4.4–5.3 s and peak to 2.08 GB.
- **Zero-accuracy steady-RSS stack:** direct-path disk cache (−~610 MB) + IOBinding 1 key × 1 slot (−~95 MB: live buffers 128→33.6 MB) + LinPos tail LRU 2→1 (−~25–33 MB) + trimmed 1024-row pos-buffer prefix model (−~37–90 MB, bit-exact T≤512) → **~1.70 GB steady, ~3.0 s startup, ~1.5–1.9 GB peak** for 652.7 MB disk at W128; **~1.63–1.66 GB** when combined with W96. Without disk cache, the last three trims take in-memory steady RSS to ~2.31 GB (W128) / ~2.27–2.30 GB (W96). Dropping `linpos_cache` saves ~270 MB more at +32 ms/steady chunk; arena OFF saves ~537 MB at +41 % chunk time.
- **KV cache is only 25.17 MB (1.0 % of RSS).** fp16/bf16 halve it (save 12.6 MB), int8 quarters it (save 18.7 MB) — but Python-side codec round-trips cost **79–131 ms/chunk** (measured) and peak Python memory rises (compressed + decoded arrays coexist). Per-head SVD low-rank costs ~2.6 s/chunk and rank 64 saves 0 bytes at W=128. **Reject Python-side KV compression/low-rank for single-stream RSS; in-graph dtype/kernel work would still save ≤19 MB.**
- **Window / eviction / compression accuracy results (full Libri 60+30 + long-27, plain `sess.run` runner):**
  - **`W96` (L=W=96, T_total≤136) is accuracy-preserving:** Libri clean **2.63/1.10**, other **3.13/1.08** (identical to U24; 0 word edits, 3 punctuation/tokenization-only transcript diffs); long-27 raw WER **6.86 %** (vs 6.94 %), **same 2 collapses**, 0 new, 26/27 exact. Deterministic savings: LinPosCache worst **249→174 MB** (pinned 183→120 MB; T_total max 136), KV past **25.2→18.9 MB**, KV output **33.0→26.7 MB/chunk**, shorter attention. **Adopt candidate** (re-check 180/TV/Monsoon + paired timing; then probe W88/W80).
  - **`sink16_W128` (16 sinks + 112 recent) is accuracy-neutral** (same corpus WER/CER, 0 word edits, same 2 collapses, 25/27 exact, long raw 6.86 %) **but gives no memory, compute or collapse benefit** → reject as standalone; optional `sink16_W96`.
  - **`fp16` KV is rejected:** other WER **3.13→3.29** (+0.16 pp, CER +0.04 pp, 3 word edits, 4 non-exact clips); long-27 `1790` becomes an 86-token repetitive hallucination (“the colours of the colours of…”, WER 37.5 %) instead of its 32-token blank collapse — **no longer flagged by the collapse rule, still badly wrong** — while `1455` stays collapsed; +**26.7–39.2 ms/chunk** Python codec (enc+KV RTF 0.132/0.142 vs enc 0.109/0.110) to save 12.6 MB.
  - Full `W112`, `W80`, `bf16`, `int8_kivi`, `int8_tok`, `int8_head` and the share/head probes did not get a lock window after the 14:48 run (heavy lock starvation on the shared box); code is ready in `eval_runner.py` / `probe_runner.py`, microbench already rejects the Python codec on cost.
- **Long-context robustness:** U24's 2 collapses (`known:1455`, `test-clean_long:1790`) are unchanged by W96 and sink16; fp16 perturbs 1790 into a repetition loop. Collapse is caused by the zero right conv pad at the chunk edge: WAVE10 mean-halo removes all 27 collapses (0/27), and sibling wave11_collapse counterfactuals show KV/conv resets at the first-zero chunk rescue both clips — cache representation alone is not a fix.

## 1. Memory audit (measured on the 8 GB i3-1115G4 box, `threads=2`, ORT CPU EP 1.22.0)

All numbers below are RSS / WS from fresh-process `psutil` traces in `wave11_kv/` (`mem_trace.json`, `mem_iobind2.json`, `mem_path_run.json`, etc.); peak = `peak_wset` for the process lifetime. The repo's earlier steady-state figure was 2.36 GB after an 18 s stream; the longer trace here (24 chunks, full pinned + 2 tail entries, 4 IOBinding slots) reaches **2475 MB**, which exposes the component sizes more clearly.

### 1.1 Steady-state breakdown (default graph, default IOBinding, full LinPosCache, W=128)

| Component | MB (RSS) | Notes |
|---|---:|---|
| Python + numpy + onnxruntime runtime (fresh start) | 48.4 | start before model |
| Main patched ORT session (after `create_ort_session`; includes runtime + retained bytes/page heap) | 1894.0 | stage RSS; private 2465.7 MB; serialized patched ONNX is 586.5 MB |
| LinPos prefix ORT session (incremental) | 93.8 | prefix model 66.1 MB = 24×1.05 MB uint8 weights + 41.0 MB float32 pos buffer + ORT overhead |
| TDT decoder + joiner ORT sessions (incremental) | 18.5 | dec 7.26 MB + joiner 1.74 MB on disk |
| LinPosCache populated (9 pinned T=40..168 + 2 tail T=153,137) | 240.0 | pinned 183.1 MB + tails 56.9 MB (repo report: 237.2 MB) |
| IOBinding output buffers (default 2 keys × 2 slots) | 128.3 | (40,168): 33.59 MB × 2 + (25,153): 30.6 MB × 2 |
| Python fp32 KV past (24 layers × K+V, W=128) | 25.17 | K 12.58 + V 12.58 MB |
| Streaming ORT arena high-water + Python temporaries/feeds (residual) | 75.5 | residual to measured steady RSS |
| **Total steady RSS (trace, no decode)** | **2475.3** | `peak_wset` 3816 MB; prior repo run 2361 MB |

**Key insight:** KV state is only **25.17 MB (1.0 %)** of RSS. The actionable memory is in how the model is loaded (1.9 GB), the LinPos cache + prefix session (~334 MB), IOBinding buffers (~128 MB), and startup transient memory (3.5–3.8 GB peak during in-memory build).

### 1.2 Startup time, transient peak, and disk-cache trade-off

In-memory graph building (`onnx.load` 652 MB → patch/prune → `SerializeToString` 587 MB → ORT session) is the cause of both the 6.5–8 s startup and a **3.5–3.8 GB transient peak**:

| Stage (in-memory default build, `mem_trace.json`) | RSS MB | peak MB | Stage s |
|---|---:|---:|---:|
| fresh process start | 48.4 | 48.4 | – |
| after `onnx.load` + patch/prune (`_build_patched_model_ex`) | 2642.7 | 2645.6 | 4.02 |
| after `m.SerializeToString()` (model proto + 586.5 MB bytes alive) | 3229.8 | **3816.3** | 0.86 |
| after deleting ModelProto | 707.6 | 3816.3 | 0.16 |
| after `onnx.checker.check_model(bytes)` | 718.2 | 3816.3 | 0.28 |
| after `create_ort_session` (bytes still alive) | 1894.0 | 3816.3 | 2.14 |
| after prefix session + TDT + encoder init | 2004.9 | 3816.3 | ~0.35 |

Fresh-process startup variants (same model/graph_opts, no streaming):

| Load path | Build s | RSS after build MB | Peak WS MB | Disk footprint | Notes |
|---|---:|---:|---:|---:|---|
| In-memory, `check=True` (repo default) | 8.14 | 1978.7 | 3538–3816 | 0 | 0.28 s of the time is the ONNX checker |
| In-memory, `check=False` | 7.74 | 1970.0 | 3811 | 0 | skipping checker saves ~0.3 s, **not** the proto peak |
| Repo `cache_dir` loader (`read_bytes` 586.5 MB + npz), `check=True` | 5.29 | 1975.7 | 2079 | 652.7 MB | 586.5 MB ONNX + 66.1 MB npz; startup −2.85 s, peak −1.5–1.7 GB |
| Repo `cache_dir` loader, `check=False` | 4.44 | 1975.3 | 2079 | 652.7 MB | |
| **Direct ORT session from cached ONNX path + npz prefix params** (`mem_path.json`) | **2.99–3.33** | **1389.1** | **1492.5** | 652.7 MB | no `read_bytes`, no checker; main session RSS 1389 MB |
| Direct path, then real streaming + full LinPosCache (`mem_path_run.json`) | 2.99 build (+0.31 data/TDT) | 1389 → **1845.6** after full cache (no TDT) | **1869.6** | 652.7 MB | verified `test-clean:0` exact U24 (3 chunks, 18 tokens, WER 0); steady chunk 244 ms mean / 232 ms median (host-window noise vs 217–270 ms in other runs); after deleting session RSS falls to 80 MB |
| In-memory + trimmed 1024-row pos-buffer prefix model (`mem_trim.json`) | noisy run (10.1 s bytes stage under contention) | **1886.3** | 3150 | 0 | prefix model 66.1→**29.4 MB**, pos buffer 41.0→**4.2 MB**; bit-exact T=1..512 (13 values, `verify_trim.json`) |

**Disk check carried out:** free space was **3.02 GB** before the cache test; the cache (586.54 MB + 66.14 MB = **652.68 MB**) fits, leaving ~2.37 GB before concurrent agents' writes (observed 1.92 GB free by cleanup time). The temp cache was deleted after measurements (free 2.53 GB). If prebuilt on disk in repo/models, it doubles the model directory footprint (encoder 652 MB → ~1.3 GB); recommend an opt-in `cache_dir` (auto-built once, optional prebuild if free disk > 1.5 GB) and **loading the cached ONNX by path** instead of `read_bytes()`.

Why direct-path loading is so much lighter: ORT keeps file-backed weights out of private commit (private 2046.9 MB vs 2465.7 MB at build; steady private 2703 MB vs 3347 MB in trace) and avoids holding a 586.5 MB Python `bytes` object. Startup peak drops from 3.5–3.8 GB to ~1.5 GB and steady RSS after full cache drops by ~600 MB with no change in graph or outputs.

### 1.3 IOBinding, arena, and Python state (zero-accuracy levers)

Clean steady-state IOBinding comparison (`mem_iobind2.json`: 14 full chunks, no tail, one session, 183.1 MB LinPos cache already populated; RSS after each run; timing is noisy due host load except where noted):

| Encoder path | IOBinding live bytes MB | RSS after MB | Δ vs default | steady chunk ms (mean) | Notes |
|---|---:|---:|---:|---:|---|
| Default: 2 keys × 2 slots | 128.1 | 2337.9 | – | 291.2 (contended first run) | keeps ramp key (40,152) + steady key (40,168) |
| 1 key × 2 slots (`io_max_keys=1`) | 67.2 | 2284.2 | −53.7 | 189.6 | steady key only |
| 1 key × 1 slot (single buffer reused) | **33.6** | **2225.1** | **−112.8** | 191.6 | safe: `_run_chunk` copies frames/conv/KV before next call |
| Plain `session.run` (no IOBinding) | 0.0 | 2167.0 | −170.9 | 411.2 (contended; 193.3 in `mem_iobind.json`) | WAVE9 quiet A/B showed IOBinding −7–10 % chunk time; keep preallocation |

- **Recommended zero-risk change:** `io_max_keys=1` and **one preallocated slot per key** (drop double buffering; not needed because outputs are copied before returning). Live buffers 128.3→33.6 MB; RSS −~95–113 MB; no reliable slowdown in paired IOBinding runs. Keeping plain `session.run` saves another ~34 MB but risks giving back the IOBinding speed gain.
- **Arena OFF** (`mem_arena_off.json` vs `mem_arena_on.json`): RSS after build 1437.0 vs 1969.4 MB (−532 MB), after full cache/stream 1879.1 vs 2415.8 MB (**−537 MB**), but steady chunk **305.9 ms vs 216.6 ms (+89 ms, +41 %)** in adjacent windows. Zero accuracy change; only for severe RAM limits, not recommended for real-time.
- Python KV past is 25.17 MB; the per-chunk KV slice creates a new 25.17 MB copy and holds old+new transiently (~50 MB). In-graph bounded KV output would remove the copy but was already shown +10–14 ms slower (docs/GRAPH_OPTIMIZATION_REPORT.md); not recommended.

### 1.4 LinPosCache memory / hit-rate policy

Cache tensor bytes depend only on `T_total`: one entry = `24 × (2·T_total−1) × 1024 × 4 B = 98,304·(2T−1) B` (T=168 → 32.93 MB; T=40 → 7.77 MB; pinned set 40..168 = **183.1 MB**; tail LRU2 worst-case +65.9 MB).

Replay of recorded U24 chunk sequences (`offline_linpos.json`; 60+30 = 90 utts/536 chunks, Libri-180 = 180/1030, long-27 = 27/341):

| Workload | utts reaching T=168 | steady chunks T=168 | Current policy misses / work | Pin steady 168 only + tail LRU2 misses / work | No cache misses |
|---|---:|---:|---:|---:|---:|
| Libri 60+30 | 9 / 90 | 33 / 536 (6.2 %) | 113/536 (21.1 %); 23.0 % of prefix work; cache 249 MB worst | 380/536 (70.9 %); 68.7 % work; cache 98.8 MB | 536 (100 %) |
| Libri 180 | 17 / 180 | 55 / 1030 (5.3 %) | 202/1030 (19.6 %); 21.3 %; 249 MB | 707/1030 (68.6 %); 67.2 %; 98.8 MB | 1030 |
| Long-27 | 19 / 27 | 74 / 341 (21.7 %) | 58/341 (17.0 %); 20.0 %; 249 MB | 259/341 (76.0 %); 66.7 %; 98.8 MB | 341 |

Offline simulation reproduces the integration hit/miss count exactly (current policy Libri90: 113 misses; long-27: 58 misses).

Policy options (all zero accuracy change; entries are pure functions of `T_total`):

| Policy | Pinned / tail MB (worst) | Misses Libri90 / long27 | Trade-off |
|---|---:|---:|---|
| Current: pin ramp 40..168 + tail LRU2 | 183.1 + 65.9 = 249.0 | 113 / 58 | fastest short-clip startup; highest memory |
| Pin ramp + tail LRU1 | 183.1 + 32.9 = **216.1** | 114 / 61 | **recommended default**; saves ~25–33 MB for +1/+3 prefix misses |
| Pin ramp + tail LRU0 | 183.1 | 227 / 68 | saves ~66 MB, +114 misses (≈2–3 s total Libri90) |
| Pin steady 168 only + tail LRU2 | 32.9 + 65.9 = **98.8** | 380 / 259 | saves **150 MB**; +267/+201 misses ≈ +4–7 s total (≈0.6–1.1 % RTF) |
| Pin {120,136,152,168} + tail LRU2 | 112.9 + 65.9 = 178.7 | 335 / 191 | intermediate |
| No pin, LRU12 (scan-resistant) | ≤395 MB | 170 / 63 | not better than pinned |
| No cache (compute on the fly) | 0 | 536 / 341 | saves cache 249 MB + prefix session 94 MB − 66 MB extra graph weights (**≈−270 MB**), costs +32 ms/steady chunk, ≈+6–12 % enc time on short sets |
| Trim pos buffer to 1024 rows (T≤512) | prefix 66.1→29.4 MB, buffer 41.0→4.2 MB | same | bit-exact T=1..512 verified; saves ≈37–90 MB prefix RSS; lazy full-buffer fallback for T>512 |

Note: only **9/90** Libri-60+30 clips ever reach T=168; 183 MB of pinned values mostly buys avoiding repeated ramp recomputation (T=40..152) on short clips. On long steady clips the pinned ramp is used only once per utterance.

### 1.5 Zero-accuracy memory/startup reductions (recommended stack)

| Change | Zero accuracy? | Expected RSS saving | Startup / peak effect | Cost |
|---|---|---:|---|---|
| (1) Disk-cache patched ONNX + npz; load **ONNX by path** directly in ORT (not `read_bytes`) | yes (verified exact U24 + ORT deterministic path) | **~610 MB steady** (2475→1865 MB incl. TDT, full cache) | **8.14→~3.0–3.3 s**; peak **3.5–3.8→1.5–1.9 GB** | 652.7 MB disk (cache keyed by src size/mtime + graph_opts); first build still has 3.8 GB peak; one-time write |
| (2) IOBinding 1 key × 1 slot | yes | **~95–113 MB** | none | none in sequential use; verified copies |
| (3) LinPos tail LRU 2→1 | yes (only recompute) | **~25–33 MB** | none | +1 miss/90 Libri clips, +3/27 long clips (~20–30 ms each once) |
| (4) Trim prefix pos buffer to 1024 rows (T≤512) | yes (bit-exact 13/13 T) | **~37–90 MB** | prefix model 66.1→29.4 MB; ~0.05–0.1 s faster prefix init | lazy fallback needed for `single_shot` T>512 (e.g., >41 s audio) |
| (5) Drop `linpos_cache` graph option (memory-optimal exact graph) | yes (bit-exact verified in graph opt report) | **~270 MB** (cache 240 + prefix 94 − extra graph weights 66) | no prefix session build (~0.45 s less) | +32 ms/steady chunk; ≈+6–12 % enc time on short sets; enc RTF 0.16–0.17 → ~0.18–0.20 |
| (6) Arena OFF | yes | **~535 MB** | build RSS −532 MB | chunk +41 % (216→306 ms); RAM-critical only |
| **Stack 1+2+3+4** | **yes** | **~1.70 GB steady** (from 2.475 GB; −775 MB, −31 %) | **~3.0 s startup; ~1.5–1.9 GB peak** | 652.7 MB disk |
| Stack 1+2+3+4+5 | yes | **~1.43 GB steady** | ~2.6–3.0 s startup; ≤1.9 GB peak | +32 ms/steady chunk |
| In-memory build + 2+3+4 (no disk) | yes | **~2.31 GB steady** (from 2.475 GB) | startup ~7.7–8.1 s; peak 3.5–3.8 GB unchanged | none |

## 2. KV-cache math, compression schemes, and accuracy evaluation

### 2.1 What the cache is, and how big the possible win is

Steady U24 geometry: Q=16 core frames, A=24 lookahead, E=40, left window L=128, cache window W=128, T_total=168; 24 layers, 8 heads, head dim 128, batch 1.

- Per-layer per-chunk KV **output**: K `[1,8,128,168]` + V `[1,8,168,128]` float32 = 1.376 MB × 24 = **33.03 MB**; plus conv-state outputs 0.39 MB + encoder output 0.16 MB → **33.59 MB/chunk** (matches `microbench_kv.json:iobinding_slot_mb_T168`).
- Retained past KV (fed as graph inputs next chunk): K `[1,8,128,W]` + V `[1,8,W,128]` × 24 float32 = **25.17 MB at W=128** (22.02 MB at W=112, 18.87 MB at W=96).
- That retained cache is only **1.0 % of 2.48 GB RSS**. Even *perfect* zero-byte past KV could save at most 25.17 MB; fp16/bf16 halves it (save 12.6 MB), int8 quarters it (save 18.7 MB).

Per-chunk cost of Python-side compression (synthetic KV with per-channel key outliers + per-token value scales; encode+decode for all 24 layers K and V, `microbench_kv.json`):

| Scheme | Stored MB (W=128) | Ratio | Python encode+decode ms/chunk | Rel. L2 err K / V | Max abs err K / V |
|---|---:|---:|---:|---|---|
| fp32 (reference) | 25.17 | 1.000 | ~0 (slice only) | 0 / 0 | 0 / 0 |
| fp16 | 12.58 | 0.500 | **79.0** | 0.00021 / 0.00021 | 0.0077 / 0.0039 |
| bf16 (RNE) | 12.58 | 0.500 | **131.3** | 0.00166 / 0.00166 | 0.0622 / 0.0312 |
| int8 per-head-token (both K/V per token-head) | 6.49 | 0.258 | **110.6** | 0.00647 / 0.00646 | 0.0874 / 0.0413 |
| int8 KIVI-style (K per-channel over tokens, V per-token) | 6.49 | 0.258 | **109.4** | 0.00558 / 0.00646 | 0.0869 / 0.0413 |
| int8 per-head (one scale per head/layer) | 6.29 | 0.250 | **101.3** | 0.01218 / 0.01320 | 0.0880 / 0.0414 |
| low-rank SVD r=16 / 32 / 64 | 25 % / 50 % / 100 % | 0.25/0.50/1.0 | **~2970 / 2650 / 2640 ms** | 0.273 / 0.196 / 0.0865 (K) | – |

Implications:
1. **Python-side compressed transfer is a net loss on this CPU**: 79–131 ms extra Python per chunk (+36–60 % over a ~217 ms chunk) to save 12.6–18.9 MB (0.5–0.8 % of RSS), while peak Python memory *increases* during the call because compressed past + decoded float32 feeds coexist.
2. **In-graph dtype change** (24/48 Cast nodes or fp16/int8 attention kernels) would remove the Python time, but standard ORT CPU EP has no fp16/int8 attention speedup here, and the retained KV saving is still ≤18.7 MB. It is only worth revisiting if paired with a custom int8/fp16 attention kernel or a much larger KV budget (many concurrent streams), not for single-stream RSS.
3. **Low-rank / merging** is dominated: at W=128, rank-64 has ratio 1.0 (zero saving) and rank-32 only halves the 25 MB while per-chunk SVD costs ~2.6 s. Learned pooling (SpeechKV, trained on 71K h) is not applicable zero-shot to a frozen encoder. A probe with rank-32 SVD runs on 2–3 short clips only and is reported separately.
4. **KIVI insight matters for int8 accuracy**: real key tensors have channel outliers, so quantizing keys per-channel (over the token axis) and values per-token is theoretically better than per-token keys; both are evaluated below.

### 2.2 Schemes evaluated (runner-side, same graph/outputs)

All full evaluations use one ORT session (`build_encoder_session`, default graph opts `linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask`, threads=2, arena on, in-memory), plain `sess.run`, custom streaming runner `kvlib.run_stream_utt` with identical Q=16/A=24/core=16/TDT decode and utterance pop-norm mel. The only differences from the repo module are: plain `sess.run` instead of IOBinding, and the KV storage/window policy below.

- **`base`**: repo U24 control — W=128, L=128, standard last-W slicing, fp32 KV. Runner smoke reproduced stored U24 exactly on 3 clips (`test-clean:0`, `test-clean:43`, `known:258`); the full 90+27 base re-run was not completed (lock starvation), so U24 numbers below are the stored references (same mels/schedule).
- **`W112`, `W96`, `W80`**: shorter bounded KV window, L=W, standard last-W slicing, fp32; T_total max 152/136/120 (all still chunk_full all-False mask, so `nomask` graph remains valid). Tests whether smaller KV compute preserves U24 accuracy/collapse behavior, and reduces IOBinding/KV/LinPos cache sizes.
- **`sink16_W128` / `sink16_W112` / `sink16_W96`**: StreamingLLM-style sink + recent cache. Once past+core exceeds W, retained past = first 16 core frames ("sinks") + last (W−16) contiguous recent frames; `cache_len = W`. Recent W−16 tokens keep exact relative distances (last token at slot W−1); 16 sinks sit at slots 0..15 (relative distances 112–127 from a steady query instead of their true distant positions). Same T_total/compute as the corresponding W, same stored bytes (plus 3.1 MB raw sinks), so this isolates the eviction/re-anchor policy.
- **`fp16`, `bf16`**: standard W=128, past K/V stored rounded to float16 / bfloat16, decoded to float32 feeds.
- **`int8_kivi`, `int8_tok`, `int8_head`**: standard W=128, symmetric int8 past K/V with per-channel key / per-token value scales (KIVI-style), per-token-head scales for both, or one scale per head; decoded to float32 feeds. Full `int8_kivi` and subset probes (`int8_tok`, `int8_head`) were queued but did not get a lock window after the 14:48 run (code ready in `kvlib.py`/`probe_runner.py`); only the microbench codec costs/errors were measured here.
- **`share_pairs`** (probe; not completed): past K/V of layer 2i is also fed to layer 2i+1 (past only; current-chunk K/V remain each layer's own); stored bytes halved. **`heads4`** (probe; not completed): past K/V heads 4..7 zeroed for all layers (current-chunk heads intact); stored bytes could be halved if compacted. Both are consistency probes for cross-layer/head sharing; a real deployment would need graph rewiring/retraining and saves at most 12–25 MB of the 2.36 GB process.
- **`lowrank32`**: rejected before full WER eval on `microbench_kv.json` math: per-head rank-32 SVD reconstruction needs ~2.65 s/chunk for all 24 layers K+V, rank 64 stores 100 % of fp32 at W=128 (no saving), and rank 32 has ~0.196 relative L2 error on key matrices.

Accuracy sets: LibriSpeech 60+30 (`wave9_wavefront/mels_libri90.npz`, U24 references from `stateful_fix/fixed_eval_l128.json` P3), long-27 (`mels_long27.npz`, U24 refs from `wave10_halo/results_main.json ctrl_U24`; collapse flags computed exactly as wave10 with stored `speech_active` from `latency_sweep/long_results.json`). Shell WER/CER use `frost.wer` marks-kept normalization (fractions below; report displays %).


### 2.3 Results

**Control verification.** The custom runner was smoke-checked against stored U24 before variant evaluation: `test-clean:0` (3 chunks, 18 tokens, exact), `test-clean:43` (2 chunks, 13 tokens, exact), `known:258` (13 chunks, 99 tokens, exact). The full U24 baseline row below is the stored reference from `stateful_fix/fixed_eval_l128.json` P3 and `wave10_halo/results_main.json ctrl_U24` (same mels, same schedule); a full 90+27 U24 re-run could not be completed because the shared lock was starved for ~2 h (see caveats). Host load dropped during the variant run (build 7.44 s, avail 4.6 GB; plain `sess.run`, no IOBinding), so **absolute RTF/ms are not comparable to older reports or across the three variants** — only within-row relations (e.g., enc vs enc+KV codec) and memory/cache sizes are comparable.

| Scheme | Libri 60+30 clean WER/CER % | Libri other WER/CER % | Exact / diffs vs U24 (of 90) ; word edits | enc RTF clean / other | chunk enc ms mean/p50/p95 (clean ; other) | KV codec ms/chunk (clean / long) | Long-27 raw WER % | collapses (new) ; collapse keys ; exact/27 | Long chunk ms mean/p50/p95 |
|---|---:|---:|---|---:|---|---:|---:|---|---|
| **U24 (stored ref, W=L=128, fp32)** | **2.63 / 1.10** | **3.13 / 1.08** | 90/90 exact ; 0 edits | (0.173 / 0.168 repo window; plain runner variable) | – | 0 (KV slice only) | **6.94** | **2/27 (0)** ; `known:1455` 39 tok/63.3 %, `test-clean_long:1790` 32 tok/65.6 % ; 27/27 | – |
| **`W96`** (L=W=96, fp32; T_total≤136) | **2.63 / 1.10** | **3.13 / 1.08** | **87/90 exact, 3 diffs ; 0 word edits** | 0.138 / 0.122 | 160/151/277 ; 144/151/194 | 3.3 / 3.4 (slice/copy only) | **6.86** | **2/27 (0)** ; `known:1455`, `test-clean_long:1790` ; 26/27 | 154/153/189 |
| **`sink16_W128`** (sinks 16 + recent 112, W=L=128) | **2.63 / 1.10** | **3.13 / 1.08** | **89/90 exact, 1 diff ; 0 word edits** | 0.120 / 0.115 | 140/148/193 ; 136/142/183 | 3.3 / 5.1 | **6.86** | **2/27 (0)** ; `known:1455`, `test-clean_long:1790` ; 25/27 | 148/149/182 |
| **`fp16`** (W=128, past K/V stored fp16) | 2.63 / 1.10 | **3.29 / 1.12 (+0.16 / +0.04 pp)** | 86/90 exact, 4 diffs ; **3 word edits** | 0.109 / 0.108 (enc+KV 0.132 / 0.131) | 127/138/171 ; 128/138/166 | **26.7 / 39.2** | 5.99* | **1/27 by rule (0 new)** ; `known:1455` 39 tok/63.3 %; **1790: 86 tok, WER 37.5 %, repetitive hallucination — still broken, no longer flagged** ; 22/27 | 136/138/162 (+KV 0.142 RTF) |

\* The 5.99 % raw WER is *not* an improvement: fp16 perturbs `1790` from blank-run collapse (32 tok, 65.6 %) into a repetitive hallucination (“…the colours of the colours of the colours of the colours of an inferior hand…”, 86 tok, 37.5 %) and keeps `1455` collapsed; `other_long:595` also regresses (2.2→4.4 %), while `354` improves (10→5 %) and `2285` improves (10.3→6.9 %).

Per-utterance differences vs U24 (from `eval_eval1.json`):

- **`W96`** — all three Libri diffs are punctuation/tokenization only with **0 word edits**: `test-other:194` (final `.` vs `?`, 46 tok), `test-other:679` (comma after “flee” attached differently, 63 vs 62 tok), `test-other:1455` (156 tok both, `wer 3.41 %` unchanged). Long-27: 26/27 exact; only `test-other_long:2285` differs (63 vs 64 tok, WER improves 10.34→6.90 %); both collapses (`known:1455`, `test-clean_long:1790`) unchanged, 0 new; raw WER 6.86 % vs 6.94 %.
- **`sink16_W128`** — only non-exact Libri clip is `test-other:1455` (155 vs 156 tok, 0 word edits, same WER); long-27 25/27 exact with `test-clean_long:319` (84 vs 86 tok, same 5.56 % WER) and `test-other_long:2285` (63 vs 64 tok, 6.90 vs 10.34 %); collapses identical 2/27, 0 new.
- **`fp16`** — Libri word edits: `test-other:582` “Hermann's”→“Hermon's” (5.26 %); `test-other:1455` 2 edits (157 tok, 5.68 %); plus tokenization-only diffs on `test-clean:2150`, `2537`. Long-27: `1790` now a 86-token repetitive loop (37.5 % WER) instead of 32-token blank collapse; `1455` still collapsed 39 tok; `595` worse (Arsinoe→Arseno), `354`/`2285` better, `678` tokenization-only.

### 2.4 What the measurements mean

**`W96` is the positive result of this wave.** At L=W=96 (T_total max 136 instead of 168):
- Corpus WER/CER on Libri 60+30 are **exactly U24** (2.63/1.10 clean, 3.13/1.08 other) with **0 word edits**; only punctuation/tokenization changes 3 transcripts. Long-27 keeps the same 2 collapses (0 new, 26/27 exact), raw WER 6.86 % vs 6.94 %.
- Deterministic memory reduction (when the pin policy is updated to `T_total = 40..136`, 7 pinned values): worst-case LinPosCache **249.0 → 173.7 MB** (pinned 183.1→120.4 MB, tail LRU2 65.9→53.3 MB; with tail LRU1 **216.1 → 147.1 MB**); KV past fp32 **25.17 → 18.87 MB**; KV outputs per chunk **33.03 → 26.74 MB** (IOBinding slot 33.59→27.30 MB); attention/rel-pos matrices 19 % shorter in T_total. Running the LinPos replay for W=96: pinned ramp 40..136 + LRU2 gives 114 misses / 18,832 work units on Libri90 (vs 113 / 20,387 at W128; 55 / 12,679 on long-27 vs 58 / 16,138), and tail LRU1 costs only +1 miss (115) on Libri90 and +4 (59) on long-27.
- Expected compute gain: attention-side ops (QK, AV, rel-pos MatMul, KV concat/outputs, softmax/transposes) shrink with T_total; from the WAVE9 profile those groups total roughly 50 profiled ms/run (FFN GEMMs ~83 ms dominate and are unchanged), so a **few-ms-per-chunk** gain is expected, not a step change. Our three-config sequence ran while host load was falling (W96 160 ms → sink 140 ms → fp16 127 ms mean for the same-ish work), so it did not resolve the W96 compute delta; do a paired A/B after integration. Even with zero speed gain, W96 is worth adopting for the memory/cache reductions alone, and it frees attention headroom for Q12/Q8 or other latency work.
- Integration details: set `left_cache=96, cache_window=96`; update `LinPosCache` pin policy to cap pinned `T_total` at `cache_window + core_q + lookahead = 136` (or `pin_base=40, pin_mod=16, max_pinned=136`); `single_shot_encode` still needs arbitrary T_new (tail LRU or trimmed prefix handles it). Re-run Libri 180, TV, Monsoon6 after switching — 3 punctuation changes on 60+30 are acceptable, but 180/TV/Monsoon were not re-evaluated here. Next probe: W88/W80 (W64 is known to collapse `known:258`; W80 sits between).

**`sink16_W128` is accuracy-neutral but not useful by itself.** It keeps U24 corpus accuracy (0 word edits) and long-27 behavior (same 2 collapses); it does not rescue collapses or reduce compute/memory (same W=128/T_total=168, plus 3.1 MB raw sinks). StreamingLLM-style sinks are not needed for this frozen encoder; reject as standalone, optionally test `sink16_W96` later to see if combining sinks with W96 improves any long-clip margins at zero cost (memory/compute unchanged vs W96).

**`fp16` KV storage is rejected.** It saves only 12.6 MB of past KV (0.5 % RSS) but:
1. slightly degrades the other-set (3.13→3.29 WER, 1.08→1.12 CER, 3 word edits) with 4 non-exact Libri clips;
2. perturbs the collapse behavior chaotically: `1790` turns into a repetitive hallucination loop (86 tokens, 37.5 % WER) and is no longer flagged by the detector rule because its WER is below 0.5 and U24's base WER is high; `1455` stays collapsed; net “1 collapse” is illusory and arguably **more dangerous** than the U24 blank run because a repetition loop may evade collapse detectors;
3. adds **26.7 ms/chunk** KV codec time on Libri90 and **39.2 ms/chunk** on long-27 (enc+KV RTF 0.109→0.132 clean, 0.110→0.142 long) and raises in-call memory (compressed past + decoded float32 feeds coexist).

**Not completed (lock starvation):** full `W112`, `W80`, `bf16`, `int8_kivi`, `int8_tok`, `int8_head` runs and the subset share/head probes were queued but did not get a lock window after the 14:48 variant run; `lowrank32` was rejected on microbench math (2.6 s/chunk SVD, no rank-64 saving, rel L2 0.196 at rank 32). Their code is in `kvlib.py`/`eval_runner.py`/`probe_runner.py` and is runnable (`run_pipeline.py --phase ...`), and the microbench (`microbench_kv.json`) already shows the Python codec cost (79–131 ms/chunk) dominates any ≤19 MB KV saving. `int8_kivi` (K per-channel / V per-token) is the only remaining compression variant worth a quick check if a lock window opens; expected verdict is still reject on overhead unless it is done inside the graph with a custom kernel.


## 3. Long-context state, collapse behavior, and relation to WAVE10 halo

- **Stored U24 reference** (not fully re-run in this window; runner smoke validated exact U24 transcripts on `test-clean:0`, `test-clean:43`, `known:258`): Libri 60+30 WER/CER 2.63/1.10 (clean) and 3.13/1.08 (other), 90/90 stored transcripts; long-27 raw WER 6.94 %, 2 collapses (`known:1455` 21.3 s, `test-clean_long:1790` 13.9 s), 27 stored U24 clips used as exact-match reference.
- **Why cache representation/eviction cannot fix the root cause:** WAVE10_HALO showed the collapse is triggered by the 4-frame zero right pad of every layer's depthwise conv at the window edge, which pollutes the lookahead frames and then enters attention K/V; replacing it with a per-channel mean halo eliminated all 27 long-27 collapses (0/27 vs 2/27) and rescued both collapse clips (halo A20: 2.45/3.62, raw long 2.34 %, 0/27; halo A24: 2.63/3.62, 2.43 %, 0/27). KV cache compression or eviction acts *downstream* of that boundary error, so it can only perturb (rescue or trigger) the chaotic greedy-TDT blank-run response; it cannot remove the OOD encoder frames themselves. The W96/sink/fp16 results in §2.3 should be read in that light: W96 and sink16 leave the same two collapses untouched; fp16 turns 1790 into a repetitive hallucination loop.
- **Window length W / L:** previous evidence: L=32 collapsed `known:1008`; L=64+slice64 collapsed `known:258` (60+30 clean 5.35 %) though it passed 1455; L=128 passed 180/60+30 but still collapsed 1455 and 1790. Our W96 result shows a smaller contiguous window can preserve U24: W=128→96 cuts KV past (25.2→18.9 MB), KV output bytes (33.0→26.7 MB), LinPosCache worst-case (249→174 MB) and shortens attention, with identical corpus WER/CER and the same 2 collapses (0 new). W112 was not run (dominated by W96); W80/W88 are the next probes (W64 known to fail `idx258`).
- **Sink + recent eviction:** keeps first 16 frames (1.28 s) as StreamingLLM-style sinks and only the most recent W−16 contiguous frames with exact recent relative distances. At W=128 this was accuracy-neutral (0 word edits, same collapses) but brought no collapse rescue and no compute/memory saving (still W=128/T_total=168 plus 3.1 MB raw sinks); testing `sink16_W96` is optional and not expected to be needed since plain W96 already preserves U24.
- **Compressed KV and collapse:** fp16 noise (rel L2 ~2e-4) already changed `1790` from a 32-token blank collapse into an 86-token repetitive hallucination (WER 37.5 %, no longer flagged) while leaving `1455` collapsed; that is a net negative for robustness. bf16/int8 perturbations are larger (microbench rel L2 1.7e-3 / 5.6–6.5e-3) and were not full-evaluated after lock starvation.
- **Complementary re-anchor/reset evidence (sibling temp artifact `wave11_collapse/cf_summary.md`, same shared box):** on the two U24 collapse clips, clearing X at the first zero-token chunk rescues both: `reset_kv_fz` gives 1455 96 tok/WER 12.24 % and 1790 75 tok/0.00 %; `reset_conv_fz` gives the same; `restart_onset`/`restart_fz` rescue both (1455 4.1–8.2 %, 1790 0–3.1 %); `reset_kv_onset` rescues 1790 (75 tok/0 %) but not 1455. Predictor-only reset at fz does not rescue 1790. Mean-halo remains the only *proactive* fix that rescues both without online detection. This supports treating collapses as transient chunk-boundary state poisoning (KV/conv) rather than a lack of long-range content: dropping/re-anchoring state at a detected zero-run can recover, but static KV eviction policies are a blunt instrument.
- **Recommendation for robustness (from WAVE10, unchanged):** if the +0.49 pp other-set WER is acceptable, mean-halo A20/A24 is the only tested mechanism that removes collapses at the source; otherwise keep the integrated Z1 collapse detector + whole-utterance fallback. A shorter W or sink cache should only be adopted if its long-27 collapse count and Libri WER match U24.

## 4. Recommended next integration items (zero-accuracy memory/startup first)

Priority order (all measured here unless marked "from docs"):

1. **P0 — Persistent patched-model disk cache loaded directly by ORT from path (not `read_bytes`).**
   - Startup **8.14 s → 2.99–3.33 s**; transient peak **3.5–3.8 GB → 1.49–1.87 GB**; post-build RSS 1979 → 1389 MB; steady RSS after full cache **2475 → ~1865 MB including TDT (−610 MB)**; verified exact U24 on `test-clean:0`; chunk speed within host noise (244 vs 217–270 ms mean in adjacent windows).
   - Disk cost **652.7 MB** (586.5 MB patched ONNX + 66.1 MB `.linpos.npz`). Free disk was 3.02 GB before; cache fits but doubles model-dir footprint. Make it opt-in (`FROST_STATEFUL_CACHE_DIR`/`cache_dir`), keyed as today (src size/mtime + graph_opts + lookahead_q); expose a `prebuild` CLI or build on first quiet run. If direct-path loader is not adopted, the existing `cache_dir` loader still gives **4.4–5.3 s startup and 2.08 GB peak** (vs 8.1 s / 3.5–3.8 GB) and is a smaller code change.
   - First-ever build still hits the 2.6–3.8 GB protobuf transient; document/guard with a free-RAM check or prebuild at install time on 8 GB boxes.
2. **P0 — Shrink IOBinding ring to 1 key × 1 slot.**
   - `StatefulParakeetEncoder`: `io_max_keys=1`; `_io_get_slot` returns one slot per key (use `slot = slots[0]` or single-slot list); outputs are copied (frames, conv state, KV slices) before the next call, so double buffering is unnecessary. Live buffers **128.3 → 33.6 MB**; measured RSS **−95–113 MB**; no slowdown observed (steady 189.6 ms 1-key/2-slot vs 191.6 ms 1-key/1-slot; default first run was host-contended). Keep IOBinding (plain `session.run` saves ~34 MB more but gave back the −7–10 % quiet IOBinding speedup in WAVE9 and is slower in repo benchmarks).
3. **P1 — LinPosCache: tail LRU 2→1 and trimmed pos buffer.**
   - `max_tail_entries=1`: saves **~25–33 MB**, costs +1 prefix miss on Libri 60+30 and +3 on long-27 (each ~20–30 ms once); zero accuracy change.
   - Trim prefix pos buffer 9999→1024 rows centered at row 4999 (covers T_total≤512): prefix model **66.1→29.4 MB**, buffer 41.0→4.2 MB, **bit-exact 13/13 T values (max_abs 0.0)**; saves ~37 MB guaranteed (measured startup RSS 1886 vs 1975 MB, noisy). For `single_shot_encode` with T_total>512 (audio >~41 s), lazily build a full-buffer prefix session or use a 2048/4096-row buffer.
   - Optional memory-first mode: pin only steady `T_total=168` (+ tail LRU1) saves **~150–180 MB**, costs ≈+4 s total prefix compute over Libri90/long27 (~+0.6–0.9 % enc RTF); or drop `linpos_cache` entirely for **~−270 MB** at +32 ms/steady chunk (≈+6–12 % enc time on short sets; bit-exact).
   - Future idea (not tested): store the 9 pinned LinPos entries in a memory-mapped file (183 MB disk at W=128, 120 MB at W=96) so clean file-backed pages are reclaimable and shareable across processes; tail LRU stays in RAM. Combined with the trimmed buffer this could remove another ~120–180 MB of private commit at the cost of 183 MB disk and cold-page faults.
4. **P1 — Robustness:** if acceptable, integrate WAVE10 mean-halo A20/A24 (0/27 long collapses, rescues 1455/1790; 2.45/3.62 or 2.63/3.62 on Libri 60+30) — the only tested fix at the collapse source. Otherwise keep detector+fallback. Do not rely on KV representation/eviction to prevent collapses.
5. **P2 — Window reduction: adopt W96 (L=W=96) after re-checking 180/TV/Monsoon and a paired timing A/B.**
   - Measured: Libri 60+30 WER/CER identical to U24 (2.63/1.10, 3.13/1.08; 0 word edits, 3 punctuation/tokenization-only transcript diffs), long-27 raw 6.86 % vs 6.94 %, same 2 collapses, 0 new, 26/27 exact. Saves deterministically: LinPosCache worst 249→174 MB (pinned 183→120 MB + tail; W96 ramp 40..136), KV past 25.2→18.9 MB, KV output 33.0→26.7 MB/chunk, IOBinding slot 33.6→27.3 MB, 19 % shorter attention T_total. Update `LinPosCache` pin policy to cap at `T_total = W+40 = 136`; keep tail LRU1 (147.1 MB worst, +1 miss Libri90 / +4 long27 vs LRU2); tail LRU2 = 173.7 MB worst. Re-run Libri 180/TV/Monsoon6 before default flip; then probe W80/W88 (W64 known fail `idx258`) and paired W96-vs-W128 chunk timing.
   - `sink16_W128`: accuracy-neutral (same corpus WER/CER, 0 word edits, same 2 collapses) but no compute/memory benefit and no collapse rescue — reject as standalone; optional `sink16_W96` check later.
   - `fp16` KV: reject (other WER 3.13→3.29, +3 word edits; `1790` becomes a 86-token repetitive hallucination at 37.5 % WER instead of blank collapse, so collapse accounting is misleading; +26.7–39.2 ms/chunk codec, saves only 12.6 MB).
   - Do **not** pursue Python-side bf16/int8 KV transfer, SVD low-rank compression (2.65 s/chunk, rank-64 saves 0 bytes at W=128), or past-only cross-layer/head sharing for single-stream RSS. In-graph fp16/int8 attention would need custom kernels and transcript validation; retained KV is only 25 MB.
6. **P3 — only if RAM is critical:** arena OFF gives **−537 MB** but +41 % chunk time; combine with pin-steady-only/dropping linpos_cache for an ~1.0–1.4 GB steady process at reduced RTF.
7. **Final projected zero-accuracy steady RSS with W96 + P0/P1 stack:** measured path-load 1846 MB (no TDT) / ~1865 MB with TDT at W128; add W96 (−66 to −93 MB LinPos, −6.3 MB KV/IO slot) and trimmed prefix (−37 MB) and 1-key/1-slot IOBinding (−94.7 MB vs default) → **~1.63–1.66 GB steady**, **~3.0–3.3 s startup**, **~1.5–1.9 GB peak**, 653 MB disk. Without disk cache: **~2.27–2.30 GB** steady, startup ~7.7–8.1 s, peak 3.5–3.8 GB. (Stack deltas additive; combinations not all measured in one process.)

## 5. Caveats and reproducibility

- Temp-only; no repo edits. Heavy ORT ran under shared `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir + 5 s poll/heartbeat, stale 15 min), `threads=2`, one encoder session at a time, in-memory graph (except disk-cache startup tests). Host was shared: chunk-ms means across windows drift ±15–40 %; paired IOBinding/arena/path RSS and transcript parity results are the reliable columns, absolute ms are window-specific. Eval runner uses plain `sess.run` (no IOBinding) and the same protocol for all three variants, but host load fell during the 3-config run (W96 160 → sink 140 → fp16 127 ms mean), so cross-variant chunk-ms deltas are confounded; within-row overheads (e.g., fp16 enc vs enc+KV) and accuracy/collapse counts are reliable.
- `onnx.checker` cost 0.28 s; skipping it does not reduce peak (proto memory dominates).
- Spark: `mels_libri90.npz` (90 utts, 626.8 s) and `mels_long27.npz` (27 utts, 421.7 s) are the committed wave9 subsets; WER/CER marks-kept `frost.wer`, no number normalization. Tiny subsets: 1 word = 0.06 pp on 60+30 clean; long-27 includes 7 failure-enriched probes + 20 out-of-set clips; collapse counts quoted on those 27 only.
- Sink policy stores 16 raw sink frames (~3.1 MB) in addition to the W-frame cache and assigns sinks clamped relative positions (slots 0..15); it is an eviction/re-anchor probe, not a trained sink mechanism.
- `share_pairs` and `heads4` only modify the **past** K/V fed to upper layers/heads while current-chunk K/V remain the layer's own; they test consistency of cache sharing, not a retrained model. `lowrank32` code uses exact per-head SVD (slow by construction); it was rejected on microbench math before a WER run.
- Subset probes (`int8_tok`, `int8_head`, `share_pairs`, `heads4`) were queued but not completed due lock starvation; probe_runner.py is fixed and runnable.
- Disk cache created in `wave11_kv/cache/` (652.7 MB) for measurements and deleted afterwards; rebuild with `mem_worker.py build_cache`.

## 6. References

- Local docs: `docs/KV_CACHE_SPEC.md`, `docs/KV_CACHE_ALL_LAYERS_REPORT.md`, `docs/STATEFUL_FIX_REPORT.md`, `docs/GRAPH_OPTIMIZATION_REPORT.md`, `docs/GRAPH_OPT_INTEGRATION_REPORT.md`, `docs/WAVE9_ENGINE_REPORT.md`, `docs/WAVE9_BENCHMARK_REPORT.md`, `docs/WAVE10_HALO_REPORT.md`.
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM), ICLR 2024, arXiv:2309.17453 — attention sinks + recent window.
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, NeurIPS 2023, arXiv:2306.14048 — attention-importance eviction.
- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024, arXiv:2402.02750 — key per-channel / value per-token quantization.
- Dong et al., *QAQ: Quality Adaptive Quantization for LLM KV Cache*, arXiv:2403.04643 — attention-aware mixed-precision KV quantization.
- Lu et al., *Compress the Cache, Not the Speech Embedding: KV Compression for Efficient Speech LLMs* (SpeechKV), arXiv:2607.06827 (Jul 2026) — learned pooling of speech-token KV inside a Speech LLM, trained on 71K h; not zero-shot applicable to a frozen encoder.
