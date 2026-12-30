# Developer handoff

Current state of the `frost-dual-state-streaming` work, for the next person continuing the repository.

## Start here

1. Read the root [`README.md`](../../README.md) for the current product and quick start.
2. Read [`../CHECKPOINT_STATE.md`](../CHECKPOINT_STATE.md) for verified metrics and limits.
3. Read [`LIVE_SERVER.md`](LIVE_SERVER.md) for the browser/API contract.
4. Read [`FROST_Q8A6_EXECUTION_RESULTS.md`](FROST_Q8A6_EXECUTION_RESULTS.md) for why `Q8A6_DEVL_utt` is recommended.
5. Use [`../HISTORICAL.md`](../HISTORICAL.md) only for earlier U24 or research context.

## Current code map

| Path | Responsibility |
|---|---|
| `experiments/frost_dual_state_live_server.py` | Localhost dual-state server, mode selection, same-model EOS refinement |
| `frost/stream/dual_state_live.py` | Pure stable/preview/commit/final event state machine |
| `frost/stream/lookahead_preview.py` | Preview speculation over already-computed lookahead frames |
| `web_ui/dual_state_live.{html,css,js}` | Browser console and mode selector |
| `frost/stream/stateful_encoder.py` | Shared Parakeet stateful encoder, TDT, normalizer, graph surgery |
| `experiments/frost_full_libri_devl_eval.py` | Resumable full-LibriSpeech and paced22 evaluation harness |

## Non-negotiable runtime constraints

- One frozen approximately 0.6B Parakeet model, ONNX Runtime 1.22.0, two CPU threads.
- One encoder session, memory-only graphs (`--cache-dir` is rejected).
- No training, second ASR model, or runtime teacher.
- Preview speculation must not mutate stable TDT state or add an encoder pass.
- Hold `heavy_eval.lock` for heavy ORT work; do not overlap evaluations or the live server.
- Keep preview, committed, and final states separate. Do not call model-clock measurements acoustic latency.

## Current modes

- `Q8A6_DEVL_utt` — browser default and best overall final accuracy. Always performs one full-utterance same-model pass at Stop.
- `Q8A6_dual_preview` — empty API request default and fast comparison. No EOS refinement.
- `Q8H8_N8_16_P3Z`, `Q8H14_N8_16_P3Z` — API-only conditional alternatives retained from locked work.

## Verification commands

```bash
python -m pytest tests/test_frost_dual_state_live.py tests/test_frost_dual_state_preview.py -q
python -m ruff check frost/stream/dual_state_live.py experiments/frost_dual_state_live_server.py tests/test_frost_dual_state_live.py experiments/frost_full_libri_devl_eval.py
node --test tests/dual_state_live_error_harness.mjs
node --check web_ui/dual_state_live.js
```

The focused suite currently has 37 Python tests and 13 browser-harness scenarios. Repository-wide pytest collection is not currently clean on Windows: it includes Linux-only modules, missing external checkpoints, and import-path shadowing from another local checkout.

## Evaluation notes

- v2 summaries fix unpaced timer nesting; use `timing_revision="nested_decode_v2"` fields. Do not reuse v1 compute RTF 0.27656.
- The v2 harness accepts only the two recorded legacy script hashes when every other model/config signature field matches. This preserves completed checkpoints without relaxing runtime checks.
- `load_checkpoint()` repairs a malformed trailing JSONL record before resume; malformed middle records raise.
- Full checkpoint: 5,559 rows. Paced checkpoint: 22 rows. Report-only assembly uses `_assembly_complete`.
- Paced22 raw-mel inputs are cached outside the repository; canary restoration provenance lives in the temporary cache, not in git.
- `results/frost_full_libri_devl_combined.json` contains identity checks, pacing details, corrected timing, and superseded full compute fields.

## Next useful checks

- Test microphone and file input with real speech on the target machine.
- Add independent acoustic alignment if acoustic word-end latency or preview WER is needed.
- Reduce Stop refinement latency only with a measured same-model alternative; do not trade away offline-equivalent final text silently.
- Run broader-domain evaluation before making leaderboard or production claims.
