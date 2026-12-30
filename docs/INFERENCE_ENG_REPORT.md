# Inference-Engineering Attack on the Stateful Streaming Encoder (U24)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp-only research (no repo edits; `%LOCALAPPDATA%\Temp\opencode\inference_eng\`).
Model built in memory only (`build_patched_model` / `build_patched_encoder_bytes`; no 600 MB ONNX on disk);
all heavy ORT work ran under the shared `heavy_eval.lock` (heartbeat thread, stale 15 min).
Artifacts: `summary.json`, `ort_bench.json`, `ort_compact.json`, `ort_final.json`, `env_inventory.json`,
`ort_verbose_summary.json`, ORT profile JSON, scripts and logs (see §8).

---

## 0. TL;DR / Verdict

* **Hardware**: Intel i3-1115G4 (Tiger Lake, 2 cores / 4 threads, `core0={0,1}`, `core1={2,3}`), **AVX2 + AVX-512F/DQ/BW/VL/VNNI**
  (OS ZMM state enabled, XCR0=0xe7), 8 GB RAM, 0.57 GB free disk. No AMX/BF16/AVX-VNNI.
* **Runtime**: `onnxruntime 1.22.0` pip CPU build; only `CPUExecutionProvider` (and Azure) available.
  **OpenVINO, onnxruntime-openvino, onnxruntime-directml, onnxruntime-genai, DirectML are not installed** (no provider DLLs in
  `onnxruntime/capi`); not tested, not installed (would replace/risk the shared ORT install on a 0.57 GB-free disk).
* **Fastest exact-output runtime config found = the current baseline**: ORT CPU EP, **intra_op_num_threads=2**, inter=1,
  sequential, `ORT_ENABLE_ALL`, arena ON, mem_pattern ON, default spinning. **No SessionOptions flag gives a reliable speedup**
  (every tested variant/thread count/IOBinding produced **bit-identical** outputs on all 74 tensors, max_abs_diff = 0.0).
* **Direct latency removed by runtime tuning is small**: ~0–25 ms of processing (0–8%). Best evidence: preallocated
  IOBinding outputs was −7–8 % (mean 285 vs 310 ms, median 293 vs 316 ms) in the one quiet window, but was not faster in two
  noisier windows. HIGH priority helps only when the box has background CPU contention (median 244 vs 316 ms in the quiet
  window at lower system load; 294 vs 340 ms in run 1; 373 vs 385 ms in run 2). Runtime tweaks alone move token lag by ≈0.01–0.03 s.
* **What unlocks latency is Q, and it is already affordable**: with A=24, L=W=128, `chunk_ms ≈ 36 + 6.9·E` ms on a quiet box:
  * **Q=12 (E=36, cadence 960 ms)**: measured steady **293 ms mean / 303 ms median / 318 ms p95** → 30% duty, 667 ms mean headroom.
    Cuts token lag by up to **0.32 s** (mean 0.16 s) and first token ≈ 3.10 s (−0.35 s). **Safe.**
  * **Q=8 (E=32, cadence 640 ms)**: measured steady **257 ms mean / 257 ms median / 289 ms p95** (min 229, max 292) → 40% duty,
    384 ms mean headroom. Cuts token lag by up to **0.64 s** (mean 0.32 s), first token ≈ 2.78 s (−0.67 s). **Feasible** on a clean
    box (2.2× p95 margin); under thermal-throttle bursts (seen in run 1: p95 673 ms, max 1289 ms) occasional 640 ms deadlines slip.
  * **Q=4 (E=28, cadence 320 ms)**: measured steady **243 ms median / 257 mean / 307 p95 / 466 max** → 80% duty, only **~13 ms p95
    headroom**. **Not reliably feasible** on this box without ~25–30% speedup (or a cooler/dedicated CPU).
* **Profile hotspot**: `ConvInteger` 29% of node time, of which **depthwise_conv (24 layers) = 103.5 ms/run (21%)** — ~4.3 ms per
  layer for a 4-tap depthwise conv over ~44 frames (an order of magnitude slower than it should be). Next: FFN
  `DynamicQuantizeMatMul` 21.9%, `MatMulIntegerToFloat` 13.3% (of which `linear_pos` 42.7 ms = 8.6%), fp32 attention `MatMul` +
  `Where` + transposes + KV `Concat` ≈ 50–60 ms (10–12%). Non-node overhead 22.8 ms (4.4%).
* **I/O & Python overhead is immaterial**: 33.6 MB ORT outputs/chunk (not 132 MB — 48 KV tensors × 0.688 MB = 33.03 MB),
  25.17 MB Python KV slice copies (~3.35 ms), feed build 0.05 ms, dict zip 0.003 ms. Total Python-side ≈ **3.4 ms/chunk (~1%)**;
  module-level wall-minus-`enc_s` 11–19 ms/chunk in noisy runs (includes ORT output teardown/GC).
* **Provisional display stream (E=24, Q16/A8)** costs ≈ 0.65× of a U24 chunk (~194–200 ms steady on the quiet box; observed
  135–252 ms/clip mean by the other agent). Sequential same-session calls fit easily at Q=16 (510/1280 ms = 40% duty) and
  Q=12 (51%); at Q=8 it is tight (71%, p95 83%) → run provisional every 2nd chunk; at Q=4 there is no room. Keep threads=2.

> **Measurement conditions caveat (read before comparing absolute ms).** This 8 GB laptop was shared with two other agents
> running lock-respecting latency sweeps for ~1 h; during our run 1 (21:52–21:57) and run 2 (22:04–22:07) the machine had been
> at sustained full load for 40+ min, was charging (battery 38→74 %, Balanced plan — unchanged), had a persistent ~0.9-core
> Chrome background load, and showed **multi-second throttling/preemption bursts** (single runs of 1–5 s; `psutil` system CPU
> 75–100 % even during 1-thread benches). Absolute numbers in those runs are inflated ~15–40 % (e.g. same U24 baseline was
> `p50 258.6 ms` in latency_sweep's 21:15–21:33 window, `323–331 ms` in its own 22:07–22:11 timing matrix, and `310–316 ms`
> in our final quiet-window run 3 at 22:16–22:18 after the other agents stopped). We therefore report **mean / median / p95 / min**
> for three runs and base the final Q-feasibility numbers on the **quiet-window run 3**, cross-checked against the earlier
> clean-window reference numbers.

---

## 1. Environment & Hardware Inventory (`env_inventory.json`)

| Item | Measured |
|---|---|
| CPU | 11th Gen Intel Core i3-1115G4 @ 3.00 GHz (Tiger Lake, family 6 model 140 stepping 1) |
| Cores / logical | **2 physical / 4 logical** (`psutil` physical=2). `GetLogicalProcessorInformationEx`: core0 = {CPU0, CPU1}, core1 = {CPU2, CPU3}; one-logical-per-core pinning = `[0, 2]` |
| Cache / RAM | L2 2.5 MB, L3 6 MB; 7.99 GB RAM (8,379,490,304 B); at idle between agents ~1.3–2.0 GB physically available |
| Disk C: | **0.57 GB free** of 233 GB (no large files written; profile JSON 10.3 MB is the only sizable artifact) |
| OS / Python | Windows 10.0.26100 (Win11 24H2), Python 3.11.4 (MSC v.1934, 64-bit), numpy 2.4.6, onnx 1.23.2 |
| ONNX Runtime | **1.22.0** (`C:\...\site-packages\onnxruntime`), device CPU; available providers: `['AzureExecutionProvider', 'CPUExecutionProvider']` |
| GPU | Intel UHD Graphics (1 GB reported), driver 30.0.101.1692 — no usable EP installed |
| Power / battery | Balanced plan (not changed); 21:25 battery 28 % unplugged → plugged; 21:36 38 % → 22:17 84 % (charging during all benches) |
| Model files | `encoder.int8.onnx` 652,282,309 B; decoder 7.26 MB; joiner 1.74 MB; tokens 9.4 KB |

**CPUID feature flags** (leaf 1 / leaf 7, own VirtualAlloc stub): AVX, FMA, OSXSAVE (XCR0=`0xe7` → XMM+YMM+ZMM state enabled),
**AVX2**, **AVX-512F, DQ, IFMA, CD, BW, VL, VBMI, VBMI2, VNNI, BITALG, VPOPCNTDQ, VP2INTERSECT**, GFNI, VAES, VPCLMULQDQ, SHA-NI.
Not present: AVX512-BF16, AVX512-FP16, AMX (bf16/tile/int8), AVX-VNNI.
→ AVX-512 VNNI int8 acceleration is available at the hardware/OS level; ORT 1.22 official CPU build's MLAS uses its best
available ISA on this CPU (the ORT verbose log does not print the chosen MLAS ISA — see §4).

**Optional packages / EPs**: `openvino` ✗, `openvino.runtime` ✗, `onnxruntime_openvino` ✗, `onnxruntime_directml` ✗,
`onnxruntime_genai` ✗, `directml` ✗, `cpuinfo` ✗ (not installed; `importlib.util.find_spec` all None; pip list has only
`onnxruntime 1.22.0`, `onnx`, `numpy`, `scipy`, `psutil`, `sherpa-onnx 2.0.4`, `librosa 0.11.0`, `pyarrow`, `soundfile`...).
`onnxruntime/capi` contains only `onnxruntime.dll` (14.86 MB), `onnxruntime_providers_shared.dll` (22 KB) and the pybind state
(18.08 MB) — **no provider DLLs** for OpenVINO / DirectML / TensorRT / CUDA. Therefore EP tests were impossible without
installing packages; installing e.g. `onnxruntime-openvino` would replace the shared `onnxruntime` package the other agents
are using and does not fit comfortably on 0.57 GB free disk → **not attempted by design**.

---

## 2. Patched Graph & Benchmark Method

* Patched Q=16 graph: **77 inputs, 74 outputs, 6217 ONNX nodes** (2713 executed after ORT optimizations, all placed on
  `CPUExecutionProvider` per verbose log). Built in memory in 3.2 s (model load+patch+checker) + 0.9 s serialize;
  bytes 652.3 MB. Session creation 2.3–4.6 s warm (15 s once under memory pressure).
* **Weights**: initializer total **609.8 MB** = 608.5 MB `uint8` (int8 weights) + 1.3 MB `float32` (+ negligible int64)
  (the 652.3 MB ONNX file includes protobuf/graph overhead). Top ops by count: Constant 1813, Mul 759, Cast 442, Unsqueeze 396,
  Reshape 312, Concat 310, Transpose 244, Shape 228, DynamicQuantizeLinear 223, MatMulInteger 217, Add 209, Gather 185,
  Slice 148, LayerNormalization 120, Sigmoid 96, Where 90, ConvInteger 77, MatMul 72, Pad 48, Softmax 24, Split 24.
* **Feeds**: exact U24 steady-state geometry — `E=T_new=40`, `cache_len=past=128`, `T_total=168`, `sub_start=1`,
  `audio_signal [1,128,328]` (8 raw-mel cache + 40×8 frames), `attn_mask [1,1,40,168]`, 24 `conv_state_k [1,1024,4]`,
  24 `past_key_k [1,8,128,128]`, 24 `past_value_k [1,8,128,128]`, deterministic random normal values (int8 conv/GEMM cost is
  data-independent). Note: with L=W=128 and `chunk_full`, `past_len ≤ 128 = L` ⇒ **the attention mask is all-False in every
  steady-state and ramp full chunk** (verified `mask.any() == False`); the graph still executes 90 `Where` nodes.
* **Timing**: `time.perf_counter_ns()` around `sess.run(None, feeds)` only (gc disabled during the timed loop; outputs of the
  previous iteration released before `t0`, mirroring module `enc_s` which excludes Python post-processing). Warmup 2–3,
  n=10–15 per setting. Sessions created/closed one at a time (1.4–2.4 GB private working set peak incl. 652 MB bytes).
* **Runs**:
  * **Run 1** (`ort_bench.json`, 21:52:18–21:57:44, 5.5 min hold): full matrix + profile + E-scaling + module Q=16/12/8/4.
    `best_threads` picked as 4 from a noisy first pass. System contended/throttled (see caveat).
  * **Run 2** (`ort_compact.json`, 22:04:11–22:07:18, 3.1 min hold): re-run threads 2/4/1, baseline extras, options, affinity,
    module Q=16/8/12. Still noisy (bursts to 2–5 s in some windows); `best_threads=2`.
  * **Run 3** (`ort_final.json`, 22:16:35–22:18:00, 84 s hold, box quiet — no other agent running): threads=2 default,
    IOBinding, E=24/32/40, HIGH priority, threads=4, threads=1, spin_off, module Q=8 and Q=12. **Primary source for absolute
    numbers**, still ~15–20 % slower than the 21:15–21:33 clean window (battery charging, residual heat).

---

## 3. ORT Session Benchmarks

### 3.1 Thread scaling (inter=1, arena on, mem_pattern on, ORT_ENABLE_ALL, sequential; E=40, T_total=168)

| intra_op threads | Run 1 mean / med / p95 / min (ms) | Run 2 mean / med / p95 / min (ms) | Run 3 (quiet) mean / med / p95 / min (ms) | Speedup vs 2-thread (median; mean in parentheses) | Exact outputs |
|---|---|---|---|---|---|
| 1 | 579.1 / 524.6 / 1026.9 / 332.8 | 459.5 / 455.4 / 526.1 / 389.4 | 469.6 / 473.7 / 541.6 / 360.0 | run 2: 0.74× (0.77×); run 3: 0.67× (0.66×) | identical (maxdiff 0) |
| **2** | 348.7 / 340.8 / 399.2 / 297.7 | 351.7 / 339.1 / 436.5 / 293.5 | **310.4 / 315.9 / 342.0 / 248.1** | **1.00×** | reference |
| 3 | 449.9 / 357.3 / 828.8 / 319.9 | – | – | run 1: 0.95× (0.77×) | identical |
| 4 | 343.3 / 333.2 / 401.4 / 312.0 | 507.2 / 480.8 / 830.7 / 317.8 | 397.7 / 341.4 / 732.1 / 262.6 | run 1: 1.02× (1.02×); run 2: 0.71× (0.69×); run 3: 0.93× (0.78×) | identical |

* **threads=2 is the right setting** on this 2P/4L chip: 4 threads (SMT) gives no benefit, adds heat/power-limit and
  preemption bursts (run 3 mean 398 vs 310 ms, p95 732 vs 342 ms, median 341 vs 316 ms; runs 2/3 p95 732–831 ms), and
  consumes all 4 logical CPUs. Run 1's "best=4" (t=4 med 333 vs t=2 341) was a noise artefact and outside the noise it is
  never better. 3 threads was also not better (run 1 med 357 vs 341).
* 1 thread is 1.45–1.5× slower (min ratio 360/248 = 1.45; median 474/316 = 1.50) → only ~1.45× parallel scaling from 1→2
  threads (per-frame work partly memory/in-order limited; SMT adds nothing).
* Encoder RTF equivalent (chunk_ms / 1280 ms): **0.243** (run 3 mean, 2 threads); 0.26–0.28 under contention;
  earlier clean reference 0.185–0.203 (latency_sweep libri90 mean 237.1 ms = 0.185; their timing matrix at 22:07–22:11
  measured 320–324 ms mean = 0.250–0.253).

### 3.2 SessionOptions matrix (at best threads; Run 1 used threads=4, Run 2 threads=2; E=40)

| Setting | Run 1 mean / med / p95 / min (ms) | Run 2 mean / med / p95 / min (ms) | Exact outputs vs baseline | Notes |
|---|---|---|---|---|
| **Baseline** (ALL, seq, arena on, mem_pattern on, spinning default) | 340.3 / 311.1 / 496.0 / 280.2 | 380.8 / 385.5 / 444.4 / 305.4 | reference | keep |
| `session.intra_op.allow_spinning=0` | 322.0 / 313.7 / 408.8 / 257.0 | 403.6 / 370.2 / 569.7 / 349.8 | identical (0.0) | mixed: best min in run 1, worse in run 2 and run 3 (427 vs 316 median); no reliable gain |
| `enable_mem_pattern=0` (arena on) | 394.8 / 326.8 / 566.7 / 270.7 | 409.0 / 391.0 / 478.4 / 366.6 | identical (0.0) | slightly worse / neutral |
| `enable_cpu_mem_arena=0` (+ mem_pattern 0) | 480.8 / 436.2 / 704.6 / 332.3 | – | identical (0.0) | **+37–40 % slower** (per-run alloc/free) |
| `ORT_ENABLE_BASIC` | 383.2 / 370.2 / 462.7 / 333.0 | 400.7 / 418.8 / 466.3 / 296.4 | identical (0.0) | worse/neutral |
| `ORT_ENABLE_EXTENDED` | 365.6 / 348.8 / 485.8 / 280.2 | – | identical (0.0) | neutral/worse |
| `ORT_DISABLE_ALL` | 671.9 / 528.8 / 1336.5 / 298.9 | – | identical (0.0) | **~+70 % slower**; optimizer needed |
| `ORT_PARALLEL`, inter=4, intra=1 | 398.2 / 397.8 / 417.3 / 372.5 | 559.8 / 530.6 / 706.3 / 491.1 | identical (0.0) | worse (+23–44 %); node-parallel overhead dominates |
| `IOBinding` preallocated 74 output buffers | 489.1 / 395.0 / 855.2 / 343.6 | 829.7 / 593.9 / 1623.4 / 421.1 | identical (0.0) | **Run 3 quiet window: 285.0 / 293.5 / 312.4 / 240.2 = −7–8 % vs default (310.4 / 315.9 / 342.0 / 248.1)**; inconclusive across noisy runs |

* All option variants and thread counts are **bit-identical** to the baseline on all 74 outputs (float and int tensors;
  max_abs_diff = 0.0) — runtime options do not alter math.
* Conclusion: keep `ORT_ENABLE_ALL`, sequential, arena on, mem_pattern on, spinning default. The only option with any
  supporting positive signal is **IOBinding** (preallocated outputs) in the quiet run (−20–22 ms mean/median, −30 ms p95),
  which is plausible (no 33.6 MB/call output allocation/free + 74 array wrappers) but needs a proper A/B test on an idle box
  and a module API change (double-buffered output arrays); it is not free in the current module and not worth it for <2 % of lag.
* `spin_off` could still be considered if idle CPU burn between chunks matters (20 % duty cycle); it was not slower in run 1
  but slower in run 3, so not recommended for latency.

### 3.3 I/O binding & Python-side overhead breakdown (Run 1, E=40, T_total=168, kept KV lo=16 hi=144)

| Quantity | Value |
|---|---|
| ORT outputs per call (74 tensors) | **33.59 MB** total |
| — present KV outputs (48 tensors) | **33.03 MB** = 24·`present_key [1,8,128,168]` + 24·`present_value [1,8,168,128]`; **0.688 MB each** |
| — `outputs [1,1024,40]` + conv_state_next×24 + encoded_lengths | 0.164 MB + 0.393 MB + tiny |
| Past KV inputs read | **25.17 MB** (48 × 0.524 MB) + conv states 0.39 MB + audio 0.168 MB + mask 6.7 KB |
| Kept KV past after slice | 25.17 MB (48 × `[1,8,128,128]` = 0.524 MB) |
| Python feed build (window copy, mask, scalars, dict + updates) | **0.052 ms** |
| `dict(zip(out_names, outs))` | **0.0033 ms** |
| Frames extraction `ascontiguousarray(out[0,:,:16].T)` | **0.0121 ms** (65 KB copy) |
| KV key slices (24 × `ascontiguousarray(pk[:,:,:,16:144])`) | **2.089 ms** for **12.58 MB** copied (non-contiguous slice) |
| KV value slices (24 × `ascontiguousarray(pv[:,:,16:144,:])`) | **1.276 ms** for **12.58 MB** copied (also non-contiguous — both key and value copies are required) |
| **Total post-processing + feed build** | **≈ 3.40 ms/chunk (~1.1 % of a 310 ms chunk)**; independent measurement by latency_sweep's `run_profile.py` at 21:56 got 8.6 ms for the same 25.17 MB KV copy under load |
| Module-level overhead (`wall − Σ enc_s`)/chunk | 10.8–19.4 ms/chunk in Q sweeps (includes ORT output teardown/GC and `ChunkResult` construction; noisy) |

* Note the task brief said "48 K/V outputs, ~132 MB per call"; the measured size is **33.03 MB** for the 48 KV tensors
  (0.688 MB × 48) plus 0.56 MB of other outputs. Even the full output traffic (33.6 MB) + Python copies (25.2 MB) is small
  relative to the 250–310 ms compute time. The output traffic is **not** a bottleneck, and IOBinding can at most save the
  allocation/teardown of 33.6 MB/call.
* A quarter of each present KV tensor (40 frames of 168, i.e. 7.5 MB of 33 MB) is lookahead KV that is computed, emitted to
  Python, and thrown away every chunk — a graph/output-contract inefficiency, not a Python one.

### 3.4 OS / process tuning

| Test | Result (ms) | Notes |
|---|---|---|
| HIGH_PRIORITY_CLASS (run 1, threads=4) | mean 297.9 / med 294.1 / p95 332.9 (vs baseline 340.3 / 311.1 / 496.0) | same window, system CPU pinned at 100 % |
| HIGH_PRIORITY_CLASS (run 2, threads=2) | mean 368.7 / med 372.8 / p95 379.9 (vs baseline 380.8 / 385.5 / 444.4) | slightly better p95 |
| HIGH_PRIORITY_CLASS (run 3 quiet, threads=2) | mean 246.9 / med 244.5 / p95 264.8 / min 230.0 (vs default 310.4 / 315.9 / 342.0 / 248.1) | confounded: sampled system CPU 58.8 % vs 68.5 % (Chrome momentarily quieter); cannot attribute all 22 % to priority |
| threads=2 all 4 logical CPUs (run 2) | mean 472.5 / med 469.8 / p95 527.7 | noisy window; compare within-run: pinned `[0,2]` med 431.0 but p95 2986 (bursts) |
| threads=2 pinned to physical cores `[0,2]` | run 2: mean 891.4 / med 431.0 / p95 2986.2; run 1 core-only tests: `[0,1]` med 1167, `[2,3]` med 1053 | **no benefit**; pinning removes OS's ability to migrate away from a busy/SMT sibling and makes bursts worse. (Run 1's "physical_cores_only [0,1,2,3]" label was the OR of core masks = all 4 CPUs, i.e. duplicate baseline — ignore.) |
| HIGH + pinned `[0,2]` (run 2) | mean 469.7 / med 387.1 / p95 857.9 | worse than all-4-CPU + HIGH (373) |

* **Recommendation**: do not pin CPU affinity. Raising the live server process to HIGH priority is a zero-risk, reversible
  tweak that helps when the user's machine is busy (never hurt in any run; improves tail when background CPU is present),
  but it is not a substitute for Q reduction. No power-plan or battery changes made.

### 3.5 ORT profile — top ops (profiled session, threads=4, 1 warmup + 4 timed runs, 5 runs aggregated)

Profile file: `ort_profile_2026-12-17_21-56-13.json` (10.3 MB, 13,565 Node events = 2,713 nodes/run, 12 Session events).
Profiled session ran slow/contended: 518.0 ms mean run, 495.2 ms node time/run, 22.8 ms non-node overhead/run (4.4 %).
Shares are robust; absolute ms scale with machine state (on a 310 ms run multiply by ≈0.60).

| Op type | ms/run (profiled) | % node time | count/run | Main locations / notes |
|---|---|---|---|---|
| **ConvInteger** | **143.37** | **29.0 %** | 77 | **depthwise_conv 103.52 ms (24 × 4.3 ms!)**; pointwise_conv1 16.46; pointwise_conv2 11.27; pre_encode 12.1 (conv.2 7.82) |
| **DynamicQuantizeMatMul** | **108.29** | **21.9 %** | 121 | FFN linears 101.1 ms (feed_forward1/2 × linear1/2 ≈ 24.3–26.1 each); self_attn linear_out 6.37 |
| **MatMulIntegerToFloat** | **65.94** | **13.3 %** | 96 | **linear_pos 42.74 ms**; linear_v 7.98; linear_q 7.67; linear_k 7.55 |
| MatMul (fp32) | 23.64 | 4.8 % | 72 | self_attn MatMul 12.04 (fp32 pre-relpos?); MatMul_1 6.03 (QK^T over fp32 KV); MatMul_2 5.57 (AV over fp32 KV) |
| Mul | 16.99 | 3.4 % | 235 | elementwise; includes pre_encode Mul_7 2.26 / Mul_9 1.96 |
| Transpose | 15.59 | 3.1 % | 196 | attention Transpose_3 6.91; Transpose_5 1.94; Transpose_2 1.50; conv 2.02 |
| Concat | 14.89 | 3.0 % | 190 | KV cache concat: 48 nodes (`kvcache/Concat_key/value_k`) ≈ 12–13 ms + attention Concat_7 0.69 etc. |
| Where | 13.83 | 2.8 % | 90 | self_attn Where 5.21, conv Where 4.67, self_attn Where_1 3.47 (mask is all-False every chunk yet Where runs) |
| Add | 13.48 | 2.7 % | 185 | biases/residuals (depthwise bias_add 1.84, pre_encode 1.77, Add_1 1.77) |
| LayerNormalization | 11.06 | 2.2 % | 96 | 4 per layer (2.15–3.01 each) |
| QuickGelu | 10.98 | 2.2 % | 72 | feed_forward2 5.45, feed_forward1 3.62, conv 1.92 |
| Cast | 8.13 | 1.6 % | 92 | pre_encode cast 3.15 + per-layer casts |
| DynamicQuantizeLinear | 8.10 | 1.6 % | 102 | norm_self_att etc. 2.14 + per-layer |
| Reshape | 6.35 | 1.3 % | 187 | |
| Unsqueeze | 6.08 | 1.2 % | 228 | |
| Slice | 5.57 | 1.1 % | 100 | self_attn Slice_3 1.88 + pre_encode/kvcache |
| Gather | 4.40 | 0.9 % | 209 | |
| SkipLayerNormalization | 3.34 | 0.7 % | 24 | |
| Pad | 3.21 | 0.6 % | 48 | depthwise conv pads |
| Expand | 2.81 | 0.6 % | 18 | |
| Shape | 2.38 | 0.5 % | 109 | |
| Softmax | 1.40 | 0.3 % | 24 | |
| Sigmoid 0.93, Div 0.91, Split 0.84, Squeeze 0.43, Relu 1.17, Range 0.33, Equal 0.33 | | | | |
| **Node total** | **495.18** | 100 % | 2713 | |
| Non-node (framework/Python/output alloc) | 22.84 | – | – | 4.4 % of 518 ms run |

**Top individual nodes**: `/pre_encode/conv/conv.2` ConvInteger 7.82 ms; then depthwise convs of layers 16, 11, 12, 15, 10,
17, 4, 1, 13, 19, 9, 7, 5, 8, 14, 2, 18, 20, 0… (3.7–5.9 ms each; **24 nodes = 103.5 ms = 20.9 % of all node time**).

**Interpretation**
* The depthwise int8 conv (group=1024, 4-tap kernel, 1024 channels, ~44 frames) costs 4.3 ms/layer — this is a poorly
  optimized ORT `ConvInteger` kernel path (generic group-conv), not real FLOPs (~0.18 MMAC/layer). With two 1×1 pointwise
  int8 convs per layer costing only 16.5 + 11.3 ms total (24 layers), the depthwise convs are ~3.7× more expensive than both
  pointwise convs combined. **Single biggest inference-engineering target** (≈ 60 ms on a 310 ms chunk if fixed/secured via
  graph-equivalent decomposition or a oneDNN/OpenVINO EP).
* Attention machinery (24 layers): `MatMul` 23.6 (incl. 12.0 fp32 `MatMul` + QK^T/AV 11.6) + `Where` 8.7 (self_attn) +
  `linear_pos` 42.7 + Transpose_3/5/2 (~10) + KV Concat (~12.5) + Softmax 1.4 + slice/reshape/unsqueeze portion ≈
  ~100 ms (20 %) — of which the KV concat/copies and mask Where are pure cache/mask overhead. A fused attention / core-only
  KV output contract would cut this materially (graph-level).
* FFN int8 GEMMs (DynamicQuantizeMatMul 101 ms) are the legitimate compute bulk (~20 %).
* `linear_pos` (relative-position attention linear, MatMulIntegerToFloat 42.7 ms, 8.6 %) is another outsized single op.

### 3.6 Memory bandwidth & weight-read floor

| Quantity | Measured / estimate |
|---|---|
| Weights read per chunk (initializers) | **609.8 MB** (608.5 MB int8/uint8 + 1.3 MB fp32); ONNX file 652.3 MB |
| numpy bandwidth probe (64 MB > 6 MB L3, single-thread) | copy 7.44 ms → **18.03 GB/s effective** (R+W); `np.sum` 10.78 ms → 6.22 GB/s read (latency-bound, not STREAM) |
| Weight-read floor at 18 / 25 / 30 GB/s | **33.9 / 24.4 / 20.3 ms** (plus ~33 MB outputs + 25 MB inputs + KV concat 33 MB internal traffic ≈ 100 MB → +3–6 ms) |
| E-scaling fit (run 3 quiet, threads=2, same session, past=128) | E=24: 199.8 mean (193.9 med); E=32: 261.1 (273.0); E=40: 310.4 (315.9) → **chunk_ms ≈ 35.9 + 6.91·E** (means); medians → 16.9 + 7.63·E |
| Per-frame cost | **≈ 6.9 ms per extra encoder frame** (E=Q+A; 8 mel frames) |
| Conclusion | Fixed per-chunk cost (~36 ms) roughly equals the weight-read memory floor; the dominant part (~6.9 ms × E) is **compute**, not DRAM bandwidth. The graph is ~9× above its bandwidth floor. |

---

## 4. Execution Providers / Hardware

| EP / backend | Installed / available? | Tested? | Result / potential |
|---|---|---|---|
| **CPUExecutionProvider** (ORT 1.22.0, MLAS) | Yes (only usable EP) | Yes | Baseline; AVX2 + AVX-512 VNNI present at CPU/OS level. Verbose session log captured (210 lines, 78.6 KB) shows 2713/2713 nodes on CPU EP, graph transformers (NCHWc/NHWC modified 0, etc.), "Flush-to-zero and denormal-as-zero are off"; ORT verbose does **not** log the chosen MLAS ISA, so AVX-512-VNNI usage is inferred from CPU flags + official ORT 1.22 MLAS dispatch (not directly printed). |
| **OpenVINOExecutionProvider** | **No** — `openvino`, `onnxruntime-openvino` not installed; no `onnxruntime_providers_openvino.dll` in capi | No (not installable safely) | Would be the most promising alternative: oneDNN int8 conv/GEMM + depthwise conv + attention fusions; expected to address the 103 ms depthwise ConvInteger hotspot and possibly KV concat. Requires installing OpenVINO runtime + ORT-OpenVINO build (not on disk, risks replacing shared ORT). |
| **DmlExecutionProvider (DirectML)** | **No** — `onnxruntime-directml`/`directml` not installed; no DML provider DLL | No | Intel UHD iGPU exists (driver 30.0.101.1692) but no DirectML runtime. Also note the patched int8 graph with dynamic shapes and 48 KV outputs is a poor fit for DML (earlier session rejected DML); not testable here. |
| TensorRT / CUDA / ROCm / QNN / others | No NVIDIA/other accelerator; no provider DLLs | No | N/A. |
| AzureExecutionProvider | In provider list | No | Cloud EP, not usable for local low-latency streaming. |
| onnxruntime-genai | Not installed | No | N/A (generic LLM runtime, not for this graph). |

No GPU/EP path was available without breaking the shared Python environment; CPU EP remains the only executable provider.

---

## 5. What Speedup Unlocks: Chunk-Size Q Feasibility (A=24, L=128, W=128)

Model from run 3 (quiet, threads=2): `chunk_ms(E) ≈ 36 + 6.9·E` (E=Q+A; E=40 → 310 ms; E=32 → 261; E=24 → 200).
Because **no runtime setting yields a repeatable speedup**, columns "(a) current runtime" and "(b) best runtime setting found"
are the same baseline; the only candidate deltas are IOBinding (−7–8 % in run 3 only) and HIGH priority under contention
(−0 to −20 %, confounded). Measured module sweeps (`StatefulParakeetEncoder`, synthetic 25 s mel / 16–18 s, A=24, L=W=128,
steady-state chunks only, where `past=128`, `core=Q`, `T_new=Q+24`):

| Q | E=Q+A | T_total steady | Cadence Q·80 ms | Chunk ms (mean / median / p95 / min / max) | Source | RTF = chunk/cadence | Duty cycle (mean) | Headroom (mean / p95) | Deadline chunk < cadence? | Chunk phase max (Q−1)·80 ms | Token-lag floor range [1.92, (24+Q−1)·0.08] + proc | Lag cut vs Q16 (mean / max) | First-token est. (24+Q)·0.08 + proc | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Q=16** (U24) | 40 | 168 | 1280 ms | 310.4 / 315.9 / 342.0 / 248.1 / 342.6 | run 3 `t2 default` raw feeds (n=15) | 0.243 | 24 % | 970 / 938 ms | **Yes (4.0× margin)** | 1.20 s | [1.92, 3.12] + 0.25–0.32 = 2.17–3.44 s (measured p50 2.32 / p95 3.04, first 3.45) | 0 / 0 | 3.42–3.50 s | Baseline |
| | | | | (alt: module Q=16 run 1: 334.6 / 324.2 / 408.9 / 279.1; clean-window ref latency_sweep: mean 237.1 / p50 258.6 / p95 322.2) | run 1 / libri90 | 0.185–0.20 | 18–25 % | | | | | | |
| **Q=12** | 36 | 164 | 960 ms | **293.3 / 303.0 / 317.8 / 258.3 / 319.2** | run 3 module steady (n=5; first chunk 213.1 ms) | 0.306 | 31 % | 667 / 642 ms | **Yes (3.0× margin)** | 0.88 s | [1.92, 2.80] + 0.29 = 2.21–3.09 s | **−0.16 / −0.32 s** | ≈ 2.88 + 0.22 = **3.10 s** (−0.35) | **Safe, recommended** |
| | | | | (run 1: 353.9 / 322.1 / 516.4 / 287.2 n=13; compact: 291.5 / 294.4 / 295.4 n=3) | noisy | | | | | | | | | |
| **Q=8** | 32 | 160 | 640 ms | **256.5 / 256.7 / 288.9 / 229.3 / 292.0** | run 3 module steady (n=9; first chunk 228.2 ms) | 0.401 | 40 % | 384 / 351 ms | **Yes on clean box (2.2× p95 margin); slip risk under throttle bursts** | 0.56 s | [1.92, 2.48] + 0.26 = 2.18–2.74 s | **−0.32 / −0.64 s** | ≈ 2.56 + 0.22 = **2.78 s** (−0.67) | **Feasible; monitor deadline** |
| | | | | (run 1: 413.0 / 278.6 / 672.9 / 260.7 / 1288.6 n=20 — 8/20 samples hit a ~2–4× throttle burst; compact: 340.5 / 332.9 / 427.5 / 271.9) | noisy | | | | | | | | | |
| **Q=4** | 28 | 156 | 320 ms | (fit 36 + 6.9·28 = **229 ms**); measured **255.5 / 243.5 / 306.5 / 224.4 / 466.5** | run 1 module steady (n=40, 21:57 window; first chunk 213.6 ms) | 0.798 | 80 % | **64 / 14 ms** | **No / very risky** (p95 307 ≈ cadence; max 466 > 320; any burst misses) | 0.24 s | [1.92, 2.16] + 0.24 = 2.16–2.40 s | **−0.48 / −0.96 s** | ≈ 2.24 + 0.22 = **2.46 s** (−0.99) | **Not reliably feasible** |

Notes:
* "Token-lag floor range" = lookahead A·0.08 (1.92 s) + residual intra-chunk phase (0 for the last core frame up to (Q−1)·0.08
  for the first core frame) + processing time. For Q=16 the range [2.17, 3.37] s matches the reported measured p50 2.32 /
  p95 3.04 s and first token 3.45 s. Reducing Q shifts the distribution left: Q=12 by up to 0.32 s (mean 0.16 s), Q=8 by up to
  0.64 s (mean 0.32 s), Q=4 by up to 0.96 s (mean 0.48 s); first token drops by (16−Q)·0.08 s (0.32 / 0.64 / 0.96 s).
* Encoder RTF (sum enc / audio) grows as Q shrinks because each chunk reprocesses A=24 lookahead frames:
  Q16 0.19–0.26 → Q12 0.31–0.34 → Q8 0.40–0.45 → Q4 0.80. Duty remains < 1 for Q12/Q8; Q4 is at 80 % duty.
* Quality context from the latency agent's Libri 60+30 sweep (fresh clean window 21:15–21:33, `libri90_results.json`):
  U24 baseline WER clean/other 2.63 / 3.13 %, enc_rtf 0.203, chunk mean/p50/p95 237 / 259 / 322 ms; Q12_A24 2.89 / 3.79 %,
  rtf 0.315, 283 / 280 / 430 ms; Q8_A24 2.81 / 3.79 %, rtf 0.428, 261 / 243 / 468 ms; (Q8_A20 collapsed to 6.22 / 4.94 % —
  A must stay 24). So Q=12/Q=8 with A=24 keep WER within ~0.3–0.7 pt of U24 on that set while cutting latency.
* **(b) If the depthwise ConvInteger hotspot were removed** (graph-equivalent kernel rewrite or oneDNN/OpenVINO EP; not
  done here), a plausible ~60 ms saving on a 310 ms chunk would make Q=4 ≈ 200 ms vs 320 ms cadence (p95 headroom ~70–100 ms)
  — turning Q=4 from "not feasible" into "maybe feasible", and giving Q=8/Q=12 more burst headroom. That is the highest-value
  next engineering step on the runtime side.

---

## 6. Concurrency: Provisional Display Stream in the Idle Gap

U24 runs ~250–316 ms of work every 1280 ms → **20–25 % duty cycle** (~75–80 % idle). The other agent's provisional display
configs (Q16, A8, `hide_lookahead_keys=True`, E=24) cost the same graph at E=24:
* measured steady E=24 on this session/threads=2: **199.8 mean / 193.9 median / 241.0 p95 / 174.9 min ms** (run 3 quiet);
  278.8 mean / 247.5 med in noisy run 1; fit `36 + 6.9·24 = 201 ms` = **0.646× of E=40**.
* provisional_display's own stage-quality log (21:33–21:34, same clips): M8 (A=8) chunk_ms means were 135–252 ms vs U24
  132–319 ms on the same clips — ratio ≈ 0.6–0.7× (per-clip means include ramp chunks). So budget **≈ 0.65× of a U24 chunk
  ≈ 130–200 ms** for the provisional stream.

Sequential calls on the same ORT session (same 2-thread pool; ORT runs one `run()` at a time, so provisional work must sit in
the idle gap between committed chunks; no concurrency inside ORT):

| Main config | Cadence | Main chunk (mean / p95) | Provisional E=24 (mean / p95) | Sequential total (mean / p95) | Duty (mean / p95) | Feasible? |
|---|---|---|---|---|---|---|
| Q=16 (U24) | 1280 ms | 310 / 342 ms | 200 / 241 ms | **510 / 583 ms** | 40 % / 46 % | **Yes, ample** (~700 ms spare even at p95) |
| Q=12 | 960 ms | 293 / 318 ms | 200 / 241 ms | 493 / 559 ms | 51 % / 58 % | **Yes** |
| Q=8 | 640 ms | 257 / 289 ms | 200 / 241 ms | 457 / 530 ms | 71 % / 83 % | **Tight** — only 110–183 ms mean/p95 spare; a single 300 ms throttle burst or TDT decode spike blows the 640 ms deadline. Run provisional every 2nd chunk (avg ≈ 56 % duty) or drop it when backlog > 0 |
| Q=4 | 320 ms | 243 / 307 ms | 200 / 241 ms | 443 / 548 ms | 138 % | **No room** — provisional display impossible sequentially at Q=4 |

* **threads=2 vs 4**: threads=2 is the fastest here anyway (run 3: 310 vs 398 mean; 4 threads heat/contend) and leaves 2
  logical CPUs for audio/UI/Python/mel/TDT; threads=4 makes the ORT call slower and consumes the whole machine, so it does not
  improve the provisional-in-gap feasibility. **Keep threads=2; run provisional calls sequentially on the same session.**
* Note the provisional stream at Q=16/A8 has E=24 (smaller T_total=152, hidden lookahead keys in mask): cost is dominated by
  weights (~36 ms fixed) + 24 frames×6.9 ms ≈ 201 ms, so it cannot be made much cheaper than ~0.6× without reducing A or
  using a separate lightweight path. If provisional display runs at Q=8, schedule it every other chunk.

---

## 7. Verdict & Recommendations

1. **Fastest exact-output runtime config**: unchanged defaults — ORT 1.22.0 CPU EP, `intra_op_num_threads=2`, `inter_op=1`,
   sequential, `ORT_ENABLE_ALL`, arena ON, mem_pattern ON, default spinning. All tested alternatives (threads 1/2/3/4,
   arena off, mem_pattern off, BASIC/EXTENDED/DISABLED, ORT_PARALLEL inter=4, allow_spinning=0, IOBinding, HIGH priority,
   affinity) produce **bit-identical outputs** (max_abs_diff 0.0 on all 74 tensors); none beats the baseline reliably.
2. **Direct latency removed by runtime engineering**: essentially **0–25 ms** of chunk processing (IOBinding −7 % in the
   quiet window, unconfirmed in noisy windows; HIGH priority helps under background load, ~0–20 %, never harmful; Python
   overhead is only ~3.4 ms = 1 %). → token lag directly improves by ~0.01–0.03 s. **Not worth changing the module for.**
   Optional cheap wins for the live server: set the process to HIGH priority while streaming (helps when the user's machine is
   busy), and avoid pinning CPU affinity.
3. **Indirect unlock (the real lever)**: runtime is already fast enough that smaller Q is feasible with A=24 and L=W=128:
   * **Q=12** is the sweet spot: 31 % duty, 3.0× deadline margin, −0.32 s max / −0.16 s mean token lag, first token ≈ 3.10 s
     (−0.35 s). WER on Libri90 2.89/3.79 % vs 2.63/3.13 % (latency agent's sweep).
   * **Q=8** works on a clean box: 40 % duty, 2.2× p95 margin, −0.64 s max / −0.32 s mean lag, first token ≈ 2.78 s (−0.67 s);
     add a deadline/backlog guard because thermal-throttle bursts can push a chunk past 640 ms occasionally.
   * **Q=4** is NOT safely feasible at 320 ms cadence (80 % duty, 14 ms p95 margin, 466 ms max observed) unless ~25–30 % runtime
     speedup is obtained or the box is otherwise dedicated/cool.
4. **Where a real runtime speedup would come from** (all graph/backend-level, not SessionOptions): (a) replace/optimize
   **depthwise ConvInteger** (103.5 ms, 21 % of node time), (b) eliminate the 48 KV concatenation copies (~12–13 ms) and
   lookahead KV output/copy waste (13 MB of 33 MB outputs + 25 MB Python copies), (c) fuse attention / skip all-False mask
   `Where`+Cast+Transpose overhead (~40–50 ms), (d) OpenVINO/oneDNN EP (not installed; would need package install, which is
   unsafe on the shared env / 0.57 GB free disk), (e) run on a cooler/dedicated machine or stop the background Chrome load
   that consumed ~0.9 logical CPU during tests.
5. **Avoid**: `enable_cpu_mem_arena=0`, `ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC/EXTENDED`, `ORT_PARALLEL`, threads=4 or 1,
   CPU affinity pinning, and changing the module for IOBinding alone (≤1 % of end-to-end lag).

---

## 8. Artifacts (all under `%LOCALAPPDATA%\Temp\opencode\inference_eng\`; no repo edits)

| File | Contents |
|---|---|
| `REPORT.md` | this report |
| `summary.json` | consolidated tables (env, threads, options, baseline extras, profile, Q sweep, feasibility, E fit, cross-refs) |
| `ort_bench.json` | run 1 full results (threads, IOBinding, Python overhead, OS tuning, E-scaling, profile, mem BW, Q=16/12/8/4 module) |
| `ort_compact.json` | run 2 re-run (threads 2/4/1, IOBinding, HIGH priority, E-scaling, affinity t2, options, Q=16/8/12) |
| `ort_final.json` | run 3 quiet-window results (t2 default, IOBinding, E=24/32/40, HIGH, t4, t1, spin_off, Q=8, Q=12) |
| `env_inventory.json` | CPUID flags, ORT/providers, pip list, RAM/disk/battery/power plan/GPU |
| `ort_verbose_summary.json`, `ort_verbose_capture.log` | ORT verbose session log (2713 nodes all on CPU EP; no ISA line emitted) |
| `ort_profile_2026-12-17_21-56-13.json` | raw ORT profile (Node events for 5 runs) |
| `bench_enc.py`, `bench_compact.py`, `bench_final.py`, `env_inventory.py`, `ort_verbose.py`, `make_summary.py` | scripts |
| `bench_enc.log`, `bench_compact.log`, `bench_final.log` | timestamped logs with lock wait/acquire/release and per-setting lines |

Cross-references read (not modified): `latency_sweep/libri90_results.json`, `latency_sweep/timing_matrix.json`,
`provisional_display/run_quality.log`, `heavy_eval.lock` protocol.
