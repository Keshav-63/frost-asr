# Task 0.4 / Exp 3D — free per-chunk feature dump sidecar

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Status: **code + pure unit tests complete (uncommitted working-tree changes; no ORT/model inference was run).**
Base commit: `a47ad26` (contains the other agent's `RunningNormalizer.geometry_schedule` / `preview_normalize` / `stats_snapshot` changes; those are intact and untouched).

## Files changed / added

- `frost/stream/feature_dump.py` — **new** module: `FeatureDumper`, `chunk_feature_record`, `frame_norm_mean`, `build_dump_meta`, field/availability metadata.
- `frost/stream/stateful_encoder.py` — minimal optional hook (default off, 50 lines added):
  - `IncrementalTDT.__init__(tdt, *, collect_join_stats: bool = False)`; new attributes `collect_join_stats` and `last_join_stats` (cleared on `reset()` / `restore_state()`).
  - `IncrementalTDT.feed()` optionally derives real `p_blank_mean`, `token_logprob_mean`, `token_logprob_min` from the **already-computed** joiner logits (no extra ORT call, no change to argmax/skip/state logic; `last_feed_stats` is unchanged).
  - `ChunkResult.join_stats: Optional[dict] = None` (new optional field); `_decode_chunks` / `_decode_provisional_chunks` copy `last_join_stats` into it only when stats were collected.
- `experiments/full_libri_bench.py` — `--feature-dump PATH` CLI flag, dumper setup/attach, per-utterance begin/end around feed/finish, optional `summary["feature_dump"]` block.
- `experiments/earnings22_aa_bench.py` — same CLI flag and wiring (with `parent_id`, `chunk_index`, `ordinal`).
- `tests/test_feature_dump.py` — **new**, 9 pure unit tests (no ORT / model loading).

The checkpoint `_run_signature()` was **not modified** in either bench (checkpoint signature compatibility is unchanged whether the dump is off or on); dump identity lives only in the dump's own `.meta.json`.

## Exact usage

PowerShell (from repo root `C:\Users\Keshav suthar\Desktop\frost-asr`):

```powershell
# Task 0.4 full LibriSpeech (background heavy job)
$libriDump = Join-Path $env:LOCALAPPDATA 'Temp\opencode\wave15\task04_full_libri_features.jsonl'
python experiments/full_libri_bench.py --final-pass off --rescue auto --feature-dump $libriDump

# Earnings22 trigger analysis
$e22Dump = Join-Path $env:LOCALAPPDATA 'Temp\opencode\wave15\task04_earnings22_features.jsonl'
python experiments/earnings22_aa_bench.py --final-pass off --rescue auto --feature-dump $e22Dump
```

Files created next to `PATH` (all under `wave15/` when `PATH` is under `wave15/`):

- `PATH` — compact JSONL, one row per committed encoder chunk (no header/marker rows; ~309 bytes/row).
- `PATH.meta.json` — sidecar metadata: schema `frost_feature_dump_v1`, version, benchmark, full `run_signature`, `tdt_join_stats`, required/extra field lists, per-field availability notes, `meta_extra` (config/threads/final_pass/rescue/limit/splits).
- `PATH.done.jsonl` — per-utterance completion journal `{"utt_key":...,"n_chunks":N}` for resume-safe dedupe/repair.

Default `--feature-dump` is `None` → no dumper, no `collect_join_stats`, no new `on_chunk`, no extra ORT calls, no summary key, unchanged checkpoint signature.

Resume: rerun with the same `PATH` and matching `run_signature`; completed utterances are not duplicated even if a crash happened after the rows were appended and before the checkpoint row was written (rows + done marker are appended before the checkpoint row). On open, truncated/garbage lines and partial utterances without a valid done marker are dropped atomically; re-running appends them cleanly. A different run signature raises `RuntimeError` instead of mixing dumps (use a fresh dump path).

Rescued (`rescue="rewind"`) utterances: rows are buffered by `chunk_idx` and `end_utterance(final_chunks)` keeps only the final committed chunk timeline — stale pre-rescue chunks are dropped and replay chunks appear once.

## Row fields

Required fields on every row:

`chunk_idx`, `utt_id`, `idx`, `parent_id`, `n_tok`, `raw_mel_max_db`, `final_frame_norm_mean`, `joiner_p_blank_mean`, `token_logprob_mean`.

Extras (compact): `token_logprob_min`, `core`, `n_joins`, `n_blank_joins`, `frames_advanced`, `core_end_s`, `utt_key`; plus `split` (full_libri) or `ordinal` (earnings22).

Example row (single line, no spaces):

```json
{"chunk_idx":0,"utt_id":"6930-75918-0000","idx":0,"parent_id":null,"n_tok":5,"raw_mel_max_db":-1.23,"final_frame_norm_mean":2.44,"joiner_p_blank_mean":0.71,"token_logprob_mean":-0.08,"token_logprob_min":-2.1,"core":16,"n_joins":17,"n_blank_joins":12,"frames_advanced":16,"core_end_s":1.28,"utt_key":"test-clean:0","split":"test-clean"}
```

### Available vs null

| Field | Source / when real | Null when |
|---|---|---|
| `chunk_idx` | `ChunkResult.chunk` (utterance-level 0-based encoder chunk index) | never |
| `utt_id` | LibriSpeech id / Earnings22 chunk id | never (in benchmarks) |
| `idx` | full_libri: per-split utterance index; earnings22: `chunk_index` within parent call | only if caller passes None |
| `parent_id` | earnings22 `parent_id` | `null` for full_libri |
| `n_tok` | `len(ChunkResult.tokens)` | never |
| `raw_mel_max_db` | `ChunkResult.raw_mel_max` (max raw log-mel dB over chunk core frames) | `null` if no raw mel history (e.g. `feed_mel` mode) |
| `final_frame_norm_mean` | float64 mean L2 norm over `ChunkResult.frames` `[core, 1024]` (same definition as wave-13 `h01_feature_dump.py` `norm`) | never (None for empty frames) |
| `joiner_p_blank_mean` | **REAL** when join stats enabled (`--feature-dump` enables it): mean over every joiner call in the chunk of softmax P(blank) over the 1025-way vocab head | `null` if join stats not collected |
| `token_logprob_mean` | **REAL** when join stats enabled: mean over emitted tokens of log-softmax P(emitted token) over the 1025-way vocab head | `null` when no token was emitted in the chunk (blank-only chunk) or join stats not collected |
| `token_logprob_min` | min emitted-token log-softmax prob in chunk | same nulls as `token_logprob_mean` |
| `core`, `n_joins`, `n_blank_joins`, `frames_advanced`, `core_end_s` | `ChunkResult` fields / `ChunkResult.joiner` trace counts (available even without join stats) | individually null only if unavailable |

No metric is fabricated: when join stats are off, `joiner_p_blank_mean` / `token_logprob_mean` / `token_logprob_min` are explicitly `null` and `.meta.json` records `tdt_join_stats: false` plus a note. Non-finite values are sanitized to `null`. Not emitted: TDT duration-head probabilities and full path likelihood (not exposed without decode changes), blank-margin p10 (would require additional logit accumulation, not requested).

## Overhead estimate (MEASURED microbenchmark, pure numpy, no ORT)

Measured on this host with pure numpy (`VOCAB=1025`):

- join stats: `7.6 µs/join` × ~40 joins/chunk ≈ `0.30 ms/chunk`
- frame norm: `21.8 µs/chunk`
- record build + compact JSON: `~44 µs/chunk`
- **total ≈ 0.37 ms/chunk**, **0 extra ORT calls** (0 ms ORT overhead)
- 32,995 chunks (planned full-Libri count) ≈ **~12 s total** over a ~95 min run (~0.2% wall; ~0.2% of a ~170 ms U24 chunk).
- ~309 bytes/row → ~10 MB for 33k rows; handled per utterance (open/append/close), buffered rows are one utterance only (~KB).

## Default-off / bit-identical evidence

- `IncrementalTDT(..., collect_join_stats=False)` default: `last_join_stats` stays `None`; `feed()` takes the same instructions/argmax path; no state/snapshot fields added.
- `tests/test_feature_dump.py::TestIncrementalTDTJoinStats::test_default_off_bit_identical_to_stats_on`: feeds 3 slices with stats off vs on (same deterministic fake joiner) and asserts identical emitted records, `last_feed_stats`, `pieces`, `trace`, `tf`, `next_frame`, `n_frames`, `joins`, `dec_out`, LSTM states, raw/text; stats values match manual softmax/log-prob math; blank-only feed gives real `p_blank_mean` and `null` token logprob.
- `TestSessionFeatureDumpCallback::test_default_off_and_callback_does_not_mutate_outputs`: fake encoder session + real `StatefulParakeetEncoder`/`IncrementalTDT`/`StatefulParakeetSession` (pure numpy, no ORT) run end-to-end (`feed_mel` + `finish`, 8 chunks) with dump+stats on vs default off: text, raw, token pieces, chunk frames (`np.array_equal`), `n_tok`, `raw_mel_max`, `joiner` dicts all bit-identical; dump rows match chunk data and manual raw-mel max; previous `on_chunk` callback is chained and also called. Default-off session has `collect_join_stats=False`, `on_chunk=None`, `chunk.join_stats=None` and `joiner` keys unchanged.

## Test results

- `python -m pytest tests/test_feature_dump.py -q` → **9 passed** (0.64 s).
- `python -m pytest tests/test_normalizer_geometry.py -q` → **5 passed** (0.60 s; other agent's Task 0.5 tests unaffected).
- Non-model tests: `python -m pytest tests/test_feature_dump.py tests/test_normalizer_geometry.py tests/test_stateful_encoder.py -q -k "not TestStatefulEncoderModel and not TestStatefulEncoderMaskedGraph"` → **48 passed, 1 failed, 22 deselected**. The single failure was `TestGraphTransformsStructure::test_conv_halo_graph_transform` with `MemoryError` inside ONNX graph-transform pruning (`frost/stream/stateful_encoder.py:697`), under host memory pressure (heavy job may be running); unrelated to the feature dump and no other failures.
- `python -m py_compile` OK on `frost/stream/stateful_encoder.py`, `frost/stream/feature_dump.py`, `experiments/full_libri_bench.py`, `experiments/earnings22_aa_bench.py`, `tests/test_feature_dump.py`.
- `python experiments/full_libri_bench.py --help` and `python experiments/earnings22_aa_bench.py --help` show `--feature-dump PATH` (default None).

## Blockers / operational notes

- **No code blockers.** No model/ORT inference or benchmark was executed here (per instructions).
- **Important:** a running Task 0.4 process launched *before* this change (without `--feature-dump`) cannot be retrofitted; and resuming a completed checkpoint with `--feature-dump` will skip already-checkpointed utterances and produce no rows for them. To capture all 32,995 chunks, launch with `--feature-dump` from the start (or use a fresh `--ckpt-dir` / `--out-json`).
- Existing dump path reuse is guarded by `.meta.json` run signature; use a fresh `wave15/` path per config/rescue/final-pass combination.
