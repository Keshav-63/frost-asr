# Wave-15 Phase 1 scaffold — Exp 1A lookahead decode + Exp 1B MT-KV + Exp 1D.1 RelPos slice

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23 (IST). Repo: `C:\Users\Keshav suthar\Desktop\frost-asr`.
Scope: code scaffolding + pure unit tests only. No tracked file was modified by this agent;
`frost/stream/stateful_encoder.py` was edited concurrently by the Task 0.5 agent (it landed at
23:46:57 and now exposes `RunningNormalizer.preview_normalize(raw_mel_tail, *, blend_tail=False)`,
`stats_snapshot()` and generalized `set_encoder_geometry`). The offline Libri job released
`heavy_eval.lock` at ~01:29, after which two tiny 1-utterance ORT smokes were run under the lock
(§6); no full benchmark was launched.

## 1. New files

| Path | Purpose |
|---|---|
| `experiments/mtkv_proto.py` | Exp 1B MT-KV prototype skeleton: pure helpers (`cycle_schedule`, `relpos_full_slice`, `relpos_used_slice`, `relpos_slice_bounds`), `HeavyLock`, `MTKVEncoder` (full-output capture subclass of `StatefulParakeetEncoder`), `MTKVEngine` (spine + probes + commit + EOS), `run_u24_baseline`, `compare_parity`, §8.3 JSON schema builder, `Checkpoint`, 12-canary list, CLI. |
| `experiments/exp1a_lookahead.py` | Exp 1A lookahead-row speculative decode: `LookaheadEncoder` (overrides only `_io_run` to copy `out[0]`; attaches `lookahead_frames = full[core:E]`), speculative TDT pass with snapshot/restore, per-token `local_j` / `horizon = T_new-1-j`, `WER(h)` tiling, token survival, extra decode ms/chunk, dataset loaders (libri90/long27/tv/monsoon6/canaries/sample282), checkpoint + §8.3 JSON, CLI. |
| `tests/test_mtkv_relpos_slice.py` | Pure-unittest (no ORT): synthetic exact-shape P-table slice identity for all E∈[6..40], past_len∈[0..128] (4515 geometries), cached `gs_linpos_params.npz` pos-buffer/DQL/projection tests, schedule/canary constants. |
| `%LOCALAPPDATA%\Temp\opencode\wave15\mtkv_scaffold.md` | This report. |
| `%LOCALAPPDATA%\Temp\opencode\wave15\relpos_ort_probe.py` | One-off prefix ORT validation (ran while lock was free; result below). |
| `%LOCALAPPDATA%\Temp\opencode\wave15\mock_mtkv_flow.py` | Pure-numpy mock-encoder/fake-TDT flow test for `MTKVEngine` (no ORT/lock). |
| `%LOCALAPPDATA%\Temp\opencode\wave15\rawmels_{canaries,tv}.npz` + meta | Pre-built raw log-mel caches (numpy frontend only) so smoke/gate runs skip frontend work. |
| `%LOCALAPPDATA%\Temp\opencode\wave15\mtkv_smoke.{json,log}`, `mtkv_smoke_ckpt/` | MEASURED 1-canary MT-KV parity smoke (`test-other:2702`, §6a). |
| `%LOCALAPPDATA%\Temp\opencode\wave15\exp1a_smoke.{json,log}`, `exp1a_smoke_ckpt/` | MEASURED 1-utt Exp 1A smoke (`sample282 test-clean:1630`, §6b). |

## 2. Exp 1D.1 single-max RelPos slice — formula + test result

Formula (from `linpos_pt` layout `[1, 8, 128, 2*T_max - 1]`; `P_T[m] = table[5000 - T_total + m]`):

```
T_total = past_len + E
full P_T (2*T_total-1 cols) = P_max[..., T_max - T_total : T_max + T_total - 1]
used prefix M = needed_relpos_cols(T_total, E) = T_total + E - 1
used P_T                   = P_max[..., T_max - T_total : T_max - T_total + M]
with T_max = past_len + E_max (E_max = 40): start = T_max - T_total = E_max - E  (plan §3 Exp 1D.1)
```

Test command / result:

```
python tests\test_mtkv_relpos_slice.py -v
Ran 6 tests in 25.2s — OK
```

* Synthetic exact-shape table (`[9999,1024]` table -> P_max `[1,8,128,335]`): **maxabs == 0.0** for all
  4515 (E, past_len) geometries, both full and used-prefix slices, and for the plan's
  `P_max[..., (E_max-E) : (E_max-E)+(T_total+E-1)]` form.
* Cached `wave12/gs_linpos_params.npz` (`pos_buffer [1,9999,1024]`):
  * raw buffer slice identity exact over T_total 6..168: maxabs 0.0.
  * numpy emulation of the prefix ORT pipeline (DynamicQuantizeLinear -> MatMulInteger -> Cast ->
    Mul -> reshape/transpose) was validated against the real prefix ORT session in
    `relpos_ort_probe.py` (lock acquired/released cleanly while free): maxabs == 0 for
    T ∈ {6,7,8,10,40,168}. Prefix compute misses: ~6.2 ms (T=6), ~2.9 ms (T=7), ~3.0 ms (T=8),
    ~2.4 ms (T=10), ~7.0 ms (T=40), ~31.9 ms (T=168).
  * **Exact slice identity (maxabs == 0.0) holds for every T_total ≥ 8** (all 4512 of the 4515
    geometries; 4515 − 3).
  * **Finding (not tolerance-adjusted): T_total ∈ {6, 7} are NOT bit-identical** under the
    unfixed per-slice DQL. The centered 11/13-row sinusoidal slices do not attain min=-1/max=+1,
    so DQL scale = 0.007843135856091976 (vs 2/255 = 0.007843137718737125 for T ≥ 8), zp = 127;
    1026/11264 (T=6) and 1038/13312 (T=7) quantized values shift by one lattice step. Layer-0
    direct projection vs P_max slice: **maxabs = 0.3763160705566406** (both vs T_max=40 and
    T_max=168; real ORT prefix session confirmed 0.376316 for direct T=6/7 vs P_168 slice, and
    0.0 for T=8/10/40). The 3 affected geometries are exactly `(E=6, past=0)`, `(E=7, past=0)`,
    `(E=6, past=1)`. MT-KV never uses T_total < 8 (first warmup probe is E=10 at s=0 -> T=10), so
    the single-max slice cache is bit-exact for every MT-KV tick; T=6/7 would need direct compute.

## 3. What is implemented / runnable without ORT

* Pure helpers and tests above; `cycle_schedule(4,16,24,6)` = warmup `[10,14,18,22,26,30,34,38]`,
  steady `[28,32,36]`, commit `40`; first probe emits `E-A_min = 4` rows (rows 0..3).
* `mtkv_proto.py --check-env`: reports `preview_normalize: true`, schedule, canary list, cache files.
* `exp1a_lookahead.py --check-env`: reports normalizer/asset availability; `--dry-run` works for
  `sample282`, `tv`, `libri90`, `long27`, `canaries`.
* 12/12 standing canaries resolved from Libri parquet and cached to
  `wave15/rawmels_canaries.npz` (171.7 s audio): `known:1008,1533,1701,567,1029,1455,1790,258`,
  `test-clean_long:319`, `test-other_long:354`, `test-other:2702`, `test-clean:1630`.
  (`known:1790` is stored as `test-clean_long:1790` in `meta_long27.json`; loader aliases it.)
* `mock_mtkv_flow.py` (pure numpy fake encoder + fake TDT, real RunningNormalizer/preview):
  verified tick order, commit spine sequence s=0,16,32,..., normalizer boundary alignment
  (commit tick asserts `preview_frames == 0` and `norm.count == abs_end`), preview frames/blend
  flags (80/112 frames blend=True at count=0; 16/48 frames blend=False once count>0; steady
  32/64/96 pending frames), EOS `finish()` tail chunks, checkpoint row JSON serialization.
  Result: `mock flow OK`.
* MT-KV engine design: probes restore the spine encoder fork and spine TDT state, run
  `_run_chunk` unmodified with `conv_halo="mean"` (halo_scale=1.0), decode rows `[0..E-A_min)`
  from the spine TDT state, then restore; commit tick restores spine, runs with `conv_halo="none"`
  (halo_scale=0.0), feeds core rows permanently, deep-copies new spine snapshot; warmup probes
  E=10/14 pass `T_expected=s+E` so the unmodified `_run_chunk` short-`conv_state_next` tail guard
  accepts them (state discarded after probe); EOS feeds remaining raw mel + `normalizer.flush()`,
  then `encoder.finish()` tail chunks (identical U24 tail geometry).
* Two-view normalizer: `preview_normalize_tail()` calls Task 0.5
  `RunningNormalizer.preview_normalize(raw, blend_tail=...)` and asserts read-only state.
  `--preview-mode auto` uses `blend_tail=False` (frozen spine stats) when `count > 0` and
  `blend_tail=True` for the uninitialized warmup ticks (`count == 0`, where frozen prior mean 0 /
  var 1 would feed raw log-mel scale); `--preview-mode blend` is the plan ablation (b);
  `--preview-mode frozen` forces frozen stats. If `preview_normalize` is absent, `MTKVBlocked` is
  raised and the CLI writes a `gate_verdict="BLOCKED"` JSON instead of a silent fallback.
* `exp1a_lookahead.py`: `LookaheadEncoder` captures `out[0]` in `_io_run` (required for chunks
  with `T_new >= core_q`; tail chunks with E < 16 have core == E and no lookahead rows). After
  core `tdt.feed(ch.frames)`, snapshots TDT, times `tdt.feed(lookahead_frames)` over rows 16..39,
  annotates each token with `local_j = frame - emitted_before` and
  `horizon = T_new - 1 - local_j` (39-j for E=40), restores TDT state. `WER(h)` is a full-utterance
  frame-ownership tiled transcript (see module docstring): for each committed core segment, tokens
  come from the earliest earlier chunk's speculative stream with `horizon >= h` covering that
  frame range, uncovered frames fall back to committed core tokens (`h=8` = previous chunk rows
  16..31; `h<8` allows two-chunks-early rows 32..39-h; `h=23` nearly committed). Token survival
  (exact LCS / n) is reported vs committed stream, vs next-chunk committed tokens, and optionally
  vs whole-file offline (`--with-offline`). Extra speculative decode ms/chunk is recorded.

## 4. Minimal upstream stateful_encoder patch for lookahead (optional; NOT applied)

`LookaheadEncoder` already works without edits via the `_io_run` override. If the main agent
prefers a native field after Task 0.5 lands:

1. In `ChunkResult` add field `lookahead_frames: Optional[np.ndarray] = None` (next to
   `conv_halo_scale`).
2. In `_run_chunk` after `frames = np.ascontiguousarray(out[0, :, :core].T)` add
   `lookahead_frames = np.ascontiguousarray(out[0, :, core:E].T) if E > core else np.zeros((0, ENC_DIM), dtype=np.float32)`
   and pass `lookahead_frames=lookahead_frames` to the `ChunkResult(...)` constructor.

## 5. Exact commands

```powershell
# pure unit test (no ORT; ~25 s)
python tests\test_mtkv_relpos_slice.py -v

# pure numpy mock flow test (no ORT, no lock)
python "$env:LOCALAPPDATA\Temp\opencode\wave15\mock_mtkv_flow.py"

# environment / asset checks (no ORT, no lock)
python experiments\mtkv_proto.py --check-env
python experiments\exp1a_lookahead.py --check-env
python experiments\exp1a_lookahead.py --datasets canaries --dry-run
python experiments\mtkv_proto.py --dataset canaries --limit 1 --dry-run

# tiny MT-KV parity smoke (when heavy_eval.lock is free; 1 canary, <1 min)
python experiments\mtkv_proto.py --dataset canaries --limit 1 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\mtkv_smoke_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\mtkv_smoke.json" --threads 2

# 12-canary gate (parity default on)
python experiments\mtkv_proto.py --dataset canaries `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\mtkv_canary_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\mtkv_canary.json" --threads 2

# Exp 1A smoke / datasets
python experiments\exp1a_lookahead.py --datasets sample282 --limit 2 `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1a_smoke_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1a_smoke.json" --threads 2
python experiments\exp1a_lookahead.py --datasets libri90,long27,tv `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1a_libri_ckpt" `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\exp1a_libri.json" --threads 2
```

Both CLIs acquire `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir lock, 5 s poll, 15 min
stale, 30 s heartbeat, released in `finally`), use `threads=2`, and load the cached `conv_halo`
graph from `wave12/rewind_onnx_cache` via `build_encoder_session(..., cache_dir=..., graph_opts=DEFAULT_GRAPH_OPTS+("conv_halo",))`.

## 6. Tiny ORT smokes (MEASURED, 2026-12-23 ~01:30, heavy_eval.lock held)

### 6a. MT-KV 1-canary parity smoke (`wave15/mtkv_smoke.json`, `wave15/mtkv_smoke_ckpt/`)

Command: `mtkv_proto.py --dataset canaries --keys test-other:2702 --limit 1 --threads 2 ...`
(cache graph loaded in 6.1 s; lock wait 25.0 s while offline job finished).

* `test-other:2702` (9.77 s): 42 committed tokens, 6 commit chunks (s=0..80) + 2 EOS tail chunks
  (s=96 core 16/E 27; s=112 core 11/E 11), 23 probe ticks (warmup E=10..38, then steady cycles
  s=16,32,48,64,80 with E=28/32/36; final cycle truncated at EOS).
* **Parity PASS: `commit_exact_vs_u24=true`, `token_diffs=0`, `maxabs_commit_frames=0.0`** across
  all 8 chunks (commit + EOS tail) vs the U24 baseline. Independently, committed `stream_text`
  equals the stored U24 reference row in `results/regression/libri_full_bench_v2/test-other.jsonl.gz`
  (`idx=2702`, `text_source=fallback_whole`, `stream_text` = "The kingdom of heaven, however, is
  with the kind of authority of the colour of the mind and why is it not with the rich,").
  `empty_count=0`, `loop_4gram_count=0`, 42 tokens.
* Normalizer two-view path exercised: warmup E=10/14 preview_frames=80/112 blend=True (count=0),
  E=18/22/... preview_frames=16/48 blend=False; steady probes preview_frames=32/64/96 blend=False;
  commit ticks preview_frames=0 with `norm.count == abs_end` asserted (all commits on 320/448/...
  boundaries). `preview_normalize` read-only guard passed.
* Compute on this 9.77 s ramp-dominated clip: `enc_s_commit_eos=1.824 s`, `enc_s_probe=4.994 s`,
  `enc_s_total=6.818 s` (`enc_rtf=0.698`, `probe_rtf=0.511`), `e2e_rtf=0.753`, `chunk_ms_mean=232.7`
  (commit/tail), `peak_rss_mb=2206`. Warmup/ramp probe ticks cost 0.14–0.26 s each because every
  new `(E,T_total)` is a LinPosCache prefix miss; this confirms Exp 1D's single-max slice cache /
  IOBinding preallocation is needed before the paced RTF gates (smoke timing is not a gate).
* Probe token survival scaffolding (LCS vs committed ids): h=6 0.231, h=8 0.242, h=12 0.267,
  h=16 0.322, h=20 0.419 (single hard clip; counts in JSON/ckpt). `mutable_wer_by_h` remains null
  (scaffold). Verdict `DIAGNOSTIC` (partial canary set, not the 12-canary gate).

### 6b. Exp 1A tiny smoke (`wave15/exp1a_smoke.json`, `wave15/exp1a_smoke_ckpt/`)

Command: `exp1a_lookahead.py --datasets sample282 --keys test-clean:1630 --limit 1 --threads 2 ...`

* `test-clean:1630` (cached pre-normalized RunningNormalizer mel, 13.88 s): LookaheadEncoder
  captured all 11 chunks (9 full E=40, tail E=30 core 16, tail E=14 core 14), 42 speculative
  lookahead tokens; speculative TDT feed+restore ran in **2.42 ms/chunk mean** (per-chunk 0.38–8.85
  ms; first chunks pay join-session warmup), 10 timed chunks.
* Committed `stream_text` matches the stored U24 streaming text for `test-clean:1630` (this clip is
  one of the known collapse clips: chunks 5–8 emit 0 core tokens; `empty_count=0`,
  `loop_4gram_count=0`; committed WER on this collapsed clip 0.7105 — smoke only, not a dataset
  metric). `WER(h)` tiling produced distinct hypotheses for h=0..23 (committed 0.7105; h=0..12
  0.6053 on this clip because earlier lookahead rows cover frames lost to the collapsed core
  chunks; h=16/20 0.6842; h=23 0.7105). `enc_s/audio` 0.165, e2e 0.179, cold start 4.01 s.
* Confirms `_io_run` capture + `lookahead_frames` attach + snapshot/restore + tiling + §8.3 JSON
  path work end-to-end. Full Exp 1A datasets are NOT run.

## 7. What remains before Exp 1B parity run / blockers

1. **Full 12-canary gate + Libri90 parity/accuracy runs not yet run** — the 1-canary smoke above
   passed; run the 12-canary command in §5 next (when lock free), then 6-clip/Libri90 paced +
   accuracy arms. Note: canary `test-other:2702` is a known collapse clip in the stored U24
   baseline (`fallback_whole`), so its committed WER is ~53% with final_pass/rescue off; the
   canary gate checks parity/empty/loops, not WER.
2. **IoBinding / LinPos cache caveats for the real run**: `io_max_keys` defaults to 2 (shape-keyed
   LRU on `(E,T_total)`), so warmup/ramp shapes rebuild output OrtValues repeatedly; steady-state
   `T_total ∈ {156,160,164,168}` at `past_len=128` — only 168 is pinned by the U24 pin policy, so
   `LinPosCache` tail misses (~7–32 ms each) occur for 156/160/164 until Exp 1D's single-max slice
   cache is wired into the encoder feed (helper + unit test only in this scaffold). Check RSS
   stays < 2.6 GB.
3. **Warmup preview normalizer choice**: at `count == 0` (warmup E=10,14) `--preview-mode auto`
   uses `blend_tail=True` (self-normalized tail). If the main agent wants the literal frozen prior
   (`x/(1+eps)`), pass `--preview-mode frozen`; this is a calibration choice, not a bug.
4. **Exp 1B metrics scaffolding**: `accuracy.mutable_wer_by_h` is left `null` pending the settled
   replay definition for provisional streams; raw per-tick tokens (frame, local_j, horizon, token,
   piece) and per-tick display snapshots are stored in checkpoint rows for offline replay / Exp 1C.
   `token_survival_by_h` is pooled LCS(probe tokens with horizon>=h, committed token ids).
   Pacing / five latency clocks are `null` (no paced run yet).
5. **Exp 1A full runs not executed**: only dry-runs and tile sanity were done (no lock). The
   `WER(h)` tiling definition is documented in `exp1a_lookahead.py`; if the main agent prefers a
   different cutoff-to-transcript convention, only `tile_transcript_at_horizon()` needs changing.
   `--with-offline` adds a whole-file single-shot pass per utterance (extra encoder time / T_new
   relpos cache memory).
6. **Monsoon6 audio absent**: `%LOCALAPPDATA%\Temp\opencode\monsoon` (`refs.json` + wavs) was not
   present on 2026-12-23; `monsoon6` loader raises a clear `FileNotFoundError`. TV wav
   (`testing_video_english_16k.wav`, 43.4 s) and ref (`results/parakeet06b_v2_local.json`) are
   present and cached (`rawmels_tv.npz`); Libri90/long27 raw mels are built on demand from the
   parquet cache and cached under `wave15/rawmels_*.npz`.
7. **`sample282_runmels.npz` is pre-normalized** (RunningNormalizer output), usable by Exp 1A
   (`--datasets sample282`, skips normalizer) but explicitly rejected by `mtkv_proto.py` because
   MT-KV's two-view normalizer needs raw pending mel + spine Welford statistics.
