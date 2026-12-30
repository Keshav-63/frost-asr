# What the results mean

This page replaces the earlier U24 peer ranking. It answers a narrower question: what can Frost claim from its own measurements, and what remains unknown?

## Best overall measured configuration

Use **`Q8A6_DEVL_utt`** when final accuracy matters more than Stop latency.

- Full LibriSpeech DEVL-final OASR WER: **2.0795%**.
- Full LibriSpeech stable streaming OASR WER: **5.2409%**.
- DEVL-final transcripts match the same-model offline transcripts on **5,559 / 5,559** utterances.
- The final improvement costs one full-utterance EOS pass at Stop: EOS refinement adds **0.0664** compute RTF over the full set and took **722 ms p50 / 1,328 ms p95** on paced22.

This is the strongest result in the repository, but “offline-equivalent final text” is not the same as “single-pass streaming” or “low Stop latency.”

## Other measured operating points

The locked evaluation uses 139 unique clips and 3,817 reference words. On that set:

| Mode | What it optimizes | Pooled OASR WER main | With conditional P3Z refinement |
|---|---|---:|---:|
| `Q8A6_DEVL_utt` | Best final accuracy | **1.965%** | — |
| `Q8A6_dual_preview` | Fast preview, no EOS | 4.847% | 3.432% |
| `Q8H8_N8_16_P3Z` | Balanced conditional refinement | 3.484% | **2.987%** |
| `Q8H14_N8_16_P3Z` | Stronger no-EOS streaming | 3.144% | 2.777% |

`Q8H14_N8_16_P3Z` is the best no-always-on-EOS alternative in that subset; `Q8H8_N8_16_P3Z` trades some accuracy for earlier preview and lower latency. Neither replaces `Q8A6_DEVL_utt` when always-on final refinement is acceptable.

## What is established

- Full LibriSpeech accuracy for stable streaming and DEVL-final output under official OASR components.
- Same-model offline equivalence for DEVL-final text on all 5,559 utterances and all 22 paced clips.
- Preview can be generated from lookahead rows without an extra encoder pass.
- One frozen model, ONNX Runtime 1.22.0, two CPU threads, memory-only graph construction.

## What is not established

- **No official leaderboard rank.** Frost has not been submitted to the multi-domain Open ASR Leaderboard. Its English short-form average requires datasets beyond LibriSpeech.
- **No acoustic latency.** Preview and stable lag use `model_clock`, not independent forced alignment.
- **No perfect real-time guarantee.** All 22 paced clips had late feeds; paced22 is small.
- **No universal accuracy claim.** Values come from LibriSpeech full test sets and locked subsets; other accents, noise, domains, and long-form audio remain to be evaluated.
- **No claim that U24 is best.** U24 is the earlier stateful baseline; its dated ranking is preserved at [`history/RANKING_U24_AFTER_FULL_LIBRI.md`](history/RANKING_U24_AFTER_FULL_LIBRI.md) for provenance only.

## Current positioning

Frost is best described as a **local, frozen-model streaming system with strong final accuracy and honest three-state output**. For `Q8A6_DEVL_utt`, the useful description is: fast enough to show a same-model preview during speech, then one same-model full-utterance pass at Stop for offline-equivalent final text.

It is not a sub-second voice-agent engine, and it is not an officially ranked leaderboard submission.
