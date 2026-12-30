# PACED token-emission latency harness

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Status

Implemented code and pure tests only. **No ONNX Runtime/model inference was run, `heavy_eval.lock` was not acquired, no packages were installed, and no tracked files were edited.** Real U24/U24H14 wall-clock numbers are therefore **NOT_MEASURED** in this report; the harness writes `MEASURED` only for a real run, `SIMULATED` for fake-session runs, and `NOT_MEASURED` for dry-runs.

Files:

- `C:\Users\Keshav suthar\Desktop\frost-asr\experiments\paced_token_latency.py`
- `C:\Users\Keshav suthar\Desktop\frost-asr\tests\test_paced_token_latency.py`
- `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave15\paced_harness.md`

## Exact real-run commands

Run from `C:\Users\Keshav suthar\Desktop\frost-asr`. These select all 12 canaries plus the first 10 libri90 items, feed at 1.0x real time in nominal 100 ms quanta, use two CPU threads, checkpoint every utterance, and keep the two result files separate for comparison.

### U24

```powershell
python experiments/paced_token_latency.py `
  --config u24 `
  --datasets canaries,libri90 `
  --libri90-limit 10 `
  --rate 1.0 `
  --feed-ms 100 `
  --threads 2 `
  --out-json results/paced_token_latency_u24.json `
  --ckpt-dir results/paced_token_latency_u24_ckpt
```

### U24H14

```powershell
python experiments/paced_token_latency.py `
  --config u24h14 `
  --datasets canaries,libri90 `
  --libri90-limit 10 `
  --rate 1.0 `
  --feed-ms 100 `
  --threads 2 `
  --out-json results/paced_token_latency_u24h14.json `
  --ckpt-dir results/paced_token_latency_u24h14_ckpt
```

Re-running the identical command resumes from `rows.jsonl`; changing config, datasets, keys, rate, feed quantum, threads, model/cache arguments, or simulation mode requires a fresh checkpoint directory. A fully resumed run does not build ORT or acquire the heavy lock. If `--out-json` is omitted, the default is `results/paced_token_latency.json`.

Optional faster batch comparisons can set, for example, `--rate 4.0`; lag remains normalized as `token_t_s / rate`, so faster replay never gets mixed with 1x wall-latency claims. `--config mtkv` enables the paced MT-KV adapter and its separate provisional timeline.

## What is measured

- Cached raw mels come from `experiments/exp1a_lookahead.py::load_dataset_items` (`canaries`, `libri90`, and optionally `tv` and other supported sets).
- Raw mel is 100 frames/s. At rate `R`, frame `n` has absolute monotonic deadline `stream_start + n * 0.01 / R`. Sleeping uses absolute deadlines; compute overruns delay subsequent feeds and remain visible as `lateness_s`/`late_feed_count`.
- Exact full-window feed boundaries are inserted in addition to regular quanta. In particular, H14 chunk 0 is fed at raw frame 256 = **2.56 s**, not delayed to 2.60 s by a 100 ms quantizer. U24 chunk 0 is frame 320 = **3.20 s**; both have the next full-window boundary at frame 448 and steady 128-frame cadence thereafter.
- `TTFT_wall_s` is first committed token-visible time minus stream start. Model build and per-utterance reset are outside stream start and reported as `cold_start_s` and `reset_s`.
- Token-visible timestamps come from the session `on_chunk` callback after incremental TDT. All tokens in one callback share that timestamp; this granularity is explicit in JSON. A per-instance `_run_chunk` tap separately records actual encoder-return timestamps without editing production files.
- Committed token lag is `visible_wall_s - token_t_s / rate`. Per-token and per-chunk gaps, first-token audio time, EOS finalize time, feed lateness, audio backlog, and throughput are retained per utterance.
- `e2e_rtf = paced_wall_s / audio_s` includes waiting and should be about 1 for a healthy 1x run. `compute_rtf = feed_and_finish_compute_s / audio_s` excludes sleeping. `throughput_x_realtime = audio_s / compute_s`. Falling behind means a feed deadline exceeded tolerance or compute RTF exceeded 1; normal EOS tail work alone does not count as falling behind.
- Output follows the mandatory §8.3 top-level schema and includes `latency_s.ttft_p50/p95`, `token_lag_p50/p95`, spine/mutable lag, token/chunk gaps, EOS percentiles, `compute.e2e_rtf`, `compute.compute_rtf`, encoder/decoder/probe RTF, and chunk compute percentiles. Percentiles are linear/type-7; token metrics are pooled and TTFT/EOS are per utterance. Full feed/chunk/token timelines are under `utterances`.
- MT-KV probe returns use the engine's provisional token records. Provisional and committed arrays/statistics/text are separate; preview pieces are never appended to committed text. If no provisional records are accessible, the label is `NOT_MEASURED`, never a zero-latency claim.
- Real model construction and all real utterance execution are inside `experiments.mtkv_proto.HeavyLock`. Dataset/output/checkpoint work has a hard **>=1.0 GiB free** preflight (the floor cannot be lowered).

## Pure tests and smoke checks

Test command:

```powershell
python -m pytest -q tests/test_paced_token_latency.py
```

Result: **14 passed, 0 failed** (0.60 s in the final run). The tests cover linear percentiles, validation, TTFT/lag/gap arithmetic, separate encoder completion timestamps, absolute feed deadlines, behind/not-behind detection, 1x-vs-2x token-content invariance, empty streams, U24/H14 schedules and exact real-adapter feed boundaries, provisional/committed separation, 1.0 GiB disk refusal, checkpoint signature/resume/truncated-tail handling, §8.3 aggregation and labels, ORT/heavy-lock-free dry-run, and real-main lock guard ordering.

No-ORT dry-run smoke (completed successfully):

```powershell
python experiments/paced_token_latency.py `
  --simulate --datasets simulated --limit 1 --dry-run `
  --out-json "$env:LOCALAPPDATA\Temp\opencode\wave15\paced_dry_run.json"
```

A non-dry fake-session CLI smoke also completed at `--rate 1000`, writing `paced_simulated_smoke.json` with `SIMULATED` labels. Its values are deterministic-harness smoke data, **not model measurements**. `python -m py_compile experiments/paced_token_latency.py tests/test_paced_token_latency.py` also passed. The host Python emitted an unrelated pre-existing `google_cloud_aiplatform` `.pth` warning; it did not affect the tests or smoke commands.
