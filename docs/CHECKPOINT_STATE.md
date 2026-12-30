# Current verified checkpoint

Updated: 2026-12-30

This is the current measured state of Frost's dual-state streaming path. Older U24 and wave research is preserved in [`HISTORICAL.md`](HISTORICAL.md).

## Recommended configuration

| Item | Value |
|---|---|
| Base model | NVIDIA Parakeet-TDT-0.6B-v2, INT8 ONNX, frozen weights |
| Runtime | ONNX Runtime 1.22.0, CPU, two threads, one encoder session |
| Graph | Patched in memory; `--cache-dir` disabled |
| Browser default | `Q8A6_DEVL_utt` |
| Fast alternative | `Q8A6_dual_preview` — keeps EOS refinement off |
| Streaming geometry | Q8 core, A6 lookahead, mean conv-halo, L128/W128 |
| Live preview | Same-model speculative TDT decode on computed lookahead rows |
| DEVL final pass | One same-model full-utterance encode and batch TDT decode at Stop |

The API default for an empty `POST /api/start` request remains `Q8A6_dual_preview`; the browser sends the selected mode explicitly.

## Full LibriSpeech

Dataset: `test-clean` 2,620 utterances + `test-other` 2,939 utterances, 5,559 total, 10.745 hours. Primary scorer: official Open ASR Leaderboard `EnglishTextNormalizer` + KaldiAlign `edit_distance(..., merge_compounds=True)`.

| Split | Stable streaming WER | DEVL-final WER | Stable CER* | Final CER* |
|---|---:|---:|---:|---:|
| test-clean | 3.0094% | **1.3472%** | 1.6547% | 0.5259% |
| test-other | 7.4790% | **2.8141%** | 4.3800% | 1.3049% |
| **Combined** | **5.2409%** | **2.0795%** | **2.9917%** | **0.9081%** |

- Stable edits: 5,547 / 105,841.
- DEVL-final edits: 2,201 / 105,841 = 1,846 substitutions, 167 deletions, 188 insertions.
- DEVL improved 1,718 utterances, worsened 195, left 3,646 unchanged.
- Final empty outputs: 0. Final loop-4-grams: 0. Stable empty outputs: 3.
- DEVL-final transcripts exactly match the archived same-model offline outputs on 5,559 / 5,559 utterances.

\* OASR-normalized grapheme CER is a diagnostic, not an official leaderboard column.

## Work-conserving 1× paced22

22 locked clips, 627 reference words, work-conserving 1× stream clock.

| Output | OASR WER | Edits | OASR-normalized CER* |
|---|---:|---:|---:|
| Stable streaming | 5.7416% | 36 / 627 | 3.9430% |
| DEVL-final | **2.2329%** | 14 / 627 | 1.0588% |

- Final edits: 12 substitutions, 1 deletion, 1 insertion.
- Final empty outputs: 0. Final loop-4-grams: 0.
- DEVL improved 2 clips, worsened 2, left 18 unchanged.
- Paced22 final transcripts match the same full-LibriSpeech utterances on 22 / 22 clips.
- Preview lag: 0.350 s p50 / 0.574 s p95 on the model clock.
- Token survival: 85.60%; visible word retraction rate: 6.39%.
- EOS refinement: 722 ms p50 / 1,328 ms p95.
- All 22 clips had late feeds, 1,475 total. The run is work-conserving but not proof of deadline adherence on this host.

## Corrected compute timing

The v2 summary avoids counting stable and preview decoding twice in unpaced rows, where the encoder timer already encloses `stream.process()`.

| Full LibriSpeech combined | Seconds | RTF |
|---|---:|---:|
| Audio | 38,682.05 | 1.0000 |
| Wall | 10,370.75 | 0.2681 |
| Streaming compute (mel + encoder/decoder) | 7,757.95 | 0.2006 |
| ASR compute excluding mel (streaming + EOS) | 10,215.67 | 0.2641 |
| Total compute including mel | 10,328.32 | **0.2670** |

The previous v1 total RTF of 0.27656 double-counted decode phases. Superseded and corrected fields are both recorded in `results/frost_full_libri_devl_combined.json`; accuracy and transcripts were unaffected.

## Artifacts

- `results/frost_full_libri_devl_eval.json` — full test-clean/test-other summary.
- `results/frost_paced22_devl_eval.json` — work-conserving 1× paced22 summary.
- `results/frost_full_libri_devl_combined.json` — combined summary, identity check, pacing details, timing correction.
- `experiments/frost_full_libri_devl_eval.py` — resumable evaluation harness with strict legacy-hash compatibility.
- `results/frost_devl_live_server_smoke.json` — real localhost DEVL lifecycle smoke.
- `docs/frost_dual_state_preview/FROST_Q8A6_EXECUTION_RESULTS.md` — locked Pareto and selection context.

## Verification

- 37 focused Python live/preview tests pass.
- 13 browser error/recovery scenarios pass.
- JavaScript syntax and focused Ruff checks pass.
- Real server smoke confirms `Q8A6_DEVL_utt`, `eos_mode=always`, `eos_refined=true`, `done`, session release, and lock release.

## Limits

- Always-on DEVL refinement adds Stop latency; use the fast-preview mode when that trade is unwanted.
- Timing is model-clock unless explicitly described as compute/wall time; no forced acoustic alignment exists.
- Paced22 is a small subset and had late feeds.
- Only LibriSpeech full-set and the locked evaluation subsets are measured; no official multi-domain leaderboard rank is claimed.
- The console is a localhost developer tool, not an authenticated production server.

For the superseded U24 checkpoint and earlier research, see [`HISTORICAL.md`](HISTORICAL.md).
