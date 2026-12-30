# Q8/A6 dual-state results

This page summarises the measured `Q8/A6` dual-state work. The earlier stage 1–4 and locked-subset report is preserved at [`../history/FROST_Q8A6_EXECUTION_RESULTS_2026-12-29.md`](../history/FROST_Q8A6_EXECUTION_RESULTS_2026-12-29.md).

## Current recommended mode

**`Q8A6_DEVL_utt`** is the best overall configuration when one same-model full-utterance pass at Stop is acceptable.

| Evaluation | Stable streaming OASR WER | DEVL-final OASR WER | Notes |
|---|---:|---:|---|
| Full LibriSpeech, 5,559 utts | 5.2409% | **2.0795%** | Final matches archived offline outputs 5,559/5,559 |
| Work-conserving 1× paced22, 627 words | 5.7416% | **2.2329%** | Final matches full-run utterances 22/22; all clips had late feeds |

Full-set final edits are 2,201 / 105,841; stable edits are 5,547. Final outputs have zero empty transcripts and zero loop-4-grams. OASR-normalized CER is 0.9081% final / 2.9917% stable as a diagnostic, not an official leaderboard column.

Corrected full-set compute RTF is **0.2670**: 0.2006 streaming plus 0.0664 for Stop-time EOS refinement. The v1 summary double-counted decode timers; the combined JSON records both superseded and corrected values.

## Locked evaluation

The locked comparison used 139 unique clips and 3,817 reference words. Values below are pooled official OASR WER, shown as main / conditional P3Z where applicable.

| Mode | Pooled | Libri90 | Long47 | Canaries | Role |
|---|---:|---:|---:|---:|---|
| `Q8A6_dual_preview` | 4.847% / 3.432% | 4.255% / 4.198% | 5.100% / 2.839% | 7.944% / 2.336% | Fast preview, no EOS |
| `Q8H8_N8_16_P3Z` | 3.484% / 2.987% | 3.278% / 3.163% | 3.312% / 2.892% | 3.505% / 2.336% | Balanced conditional refinement |
| `Q8H14_N8_16_P3Z` | 3.144% / 2.777% | 3.163% / 2.990% | 2.839% / 2.629% | 3.271% / 2.570% | Stronger no-always-on-EOS alternative |
| `Q8A6_DEVL_utt` | **1.965%** | **2.128%** | **1.788%** | **2.570%** | Best overall final accuracy |

Locked `Q8A6_DEVL_utt` details:

- 75 / 3,817 edits, zero empty outputs, zero loop-4-grams.
- Libri90 2.128%, long47 1.788%, canaries 2.570%.
- First preview 1.188 s; steady preview model-clock lag 0.313 / 0.491 s p50/p95 in the earlier locked run.
- Token survival 0.856; visible word retraction 0.064.

The later full and paced evaluations above are the primary current evidence; the locked table explains why this mode was promoted.

## Live server modes

| Mode | EOS behaviour | Status |
|---|---|---|
| `Q8A6_DEVL_utt` | Always run same-model full-utterance refinement at Stop | Browser default; recommended overall |
| `Q8A6_dual_preview` | Refinement off | API default for empty start requests; fast comparison |
| `Q8H8_N8_16_P3Z` | Conditional P3Z refinement | API-only experimental mode |
| `Q8H14_N8_16_P3Z` | Conditional P3Z refinement | API-only experimental mode |

The browser sends its selected mode explicitly. Empty API requests retain `Q8A6_dual_preview` for compatibility.

## Evaluation discipline

- Frozen model: `parakeet-tdt-0.6b-v2`, INT8 ONNX, encoder and joiner hashes recorded in results.
- ONNX Runtime 1.22.0, two threads, one encoder session, memory-only graphs.
- Primary scorer: official OASR `EnglishTextNormalizer` + KaldiAlign `merge_compounds=True`.
- Timing uses `model_clock` for preview/stable lag and is not acoustic word-end latency.
- Paced22 had late feeds on all 22 clips, 1,475 total; it does not prove perfect real-time deadline adherence.

## Artifacts

- `results/frost_full_libri_devl_eval.json`
- `results/frost_paced22_devl_eval.json`
- `results/frost_full_libri_devl_combined.json`
- `results/frost_devl_live_server_smoke.json`
- `results/frost_locked_*.json` — earlier locked evaluation results.

See [`../EVALUATION.md`](../EVALUATION.md) for scoring rules and [`../CHECKPOINT_STATE.md`](../CHECKPOINT_STATE.md) for the full current checkpoint.
