# Task 0.1c — paired `off` / `digit` timing harness

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Run command

From `C:\Users\Keshav suthar\Desktop\frost-asr` (PowerShell), in the quiet timing window:

```powershell
python experiments/paired_digit_timing.py --limit 40 --reps 2 --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave15\task01c_paired_digit_ckpt" --out-json "results\earnings22_digit_paired_timing.json"
```

These are also the default checkpoint/output locations, so `python experiments/paired_digit_timing.py --limit 40 --reps 2` is equivalent. Resume by rerunning the same command. A changed chunk set, repetition count, archived reference, or configuration is rejected; use a fresh `--ckpt-dir` and `--out-json` for a different run.

**The harness was not run.** No ORT/model inference or benchmark was executed, and `heavy_eval.lock` was not acquired. Timing remains **not measured** until the command above completes.

## Design

- Reuses `ensure_metadata`, `ensure_audio`, and `read_audio` from `experiments/earnings22_aa_bench.py`. Chunk selection is the same deterministic `parent_id` / `chunk_index` ordering followed by a prefix limit (default 40).
- Reads `results/earnings22_digit_bench.json` and verifies the archived checkpoint signature. The live session inherits the committed digit bench settings: U24, 2 threads, running normalization, `rescue=off`, `conv_halo=none`, and graph options `linpos_cache`, `linpos_pt`, `dw_exact`, `nomask`, `pre_nomask`; provisional and structure views are disabled.
- Builds only one `StatefulParakeetSession`. For each chunk, rep 1 is `off,digit`, rep 2 is `digit,off` (ABBA counterbalancing). The mode is selected and `sess.reset()` is called before every arm. Audio decoding and reset are outside the timed region.
- Times `feed_audio` plus `finish(defer_refinement=True)`, then separately times `apply_pending_refinement()`. Each checkpoint row contains `audio_s`, total/streaming wall, `enc_s`, `dec_s`, model-chunk encoder times, whole-file refinement wall, final-pass-only wall, fallback wall, gate provenance, text source, and transcript.
- The digit arm is compared exactly against `%LOCALAPPDATA%\Temp\opencode\wave13_work\earnings22_digit_ckpt\chunks.jsonl`, keyed by chunk UUID. Equality, SHA-256 values, and character-level diff contexts are recorded. Missing or changed reference text is visible rather than silently passing.
- Uses the shared mkdir lock with `owner.json` (PID/host/token), 30 s heartbeat, 5 s polling, 15 min stale recovery, and ownership-checked release. Lock waiting and model construction precede the paired chunk loop.
- `runs.jsonl` is flushed after every arm. Aggregation uses complete pairs only, so a partial resume cannot skew an arm with an unpaired run. Partial output is marked `PARTIAL_MEASURED` / `INCOMPLETE`; a fully requested run is marked `MEASURED`.
- JSON mirrors all mandatory `mtkv_proto.new_result_schema` fields and adds `paired_timing`: 80 chunk-rep deltas for the default run, 40 per-chunk cross-rep summaries, mean/median wall per arm (both run-level and per-chunk-mean distributions), aggregate RTF per arm, and digit-minus-off overhead. Headline overhead is mean paired absolute ms per chunk-run and percent of summed off-arm wall. No WER is inferred, and the contended archived 0.2301 RTF is not used.

## Files created

- `experiments/paired_digit_timing.py` — standalone harness; module import has no third-party/model dependency.
- `tests/test_paired_digit_timing.py` — pure scheduling, pairing, statistics, transcript-diff, partial-resume, and schema tests.
- `%LOCALAPPDATA%\Temp\opencode\wave15\task01c_timing_script.md` — this report.

No existing tracked file was edited.

## Validation performed

```text
py_compile OK: 2 files
tests/test_paired_digit_timing.py: 6 passed in 0.33s
```

Test command:

```powershell
python -m pytest tests/test_paired_digit_timing.py -q -p no:cacheprovider
```

The test run emitted the environment's pre-existing `google_cloud_aiplatform` `.pth` warning and a `pytest-asyncio` deprecation warning; all six tests passed. Tests do not import ORT, load a model, read audio, or acquire the heavy lock.
