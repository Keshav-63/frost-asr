# Product

## What Frost is

Frost is a local English speech-to-text engine built on frozen NVIDIA Parakeet-TDT-0.6B-v2 (INT8 ONNX). It runs on CPU and exposes a localhost web console for microphone and audio-file transcription.

The interface keeps three states separate:

- **Preview:** revisable text based on lookahead frames already computed by the encoder.
- **Committed:** stable text that will not be rewritten during the utterance.
- **Final:** the authoritative transcript produced when the user stops.

## Who it is for

Developers and researchers testing local streaming transcription on a laptop or small CPU machine, especially when they need to inspect how partial text changes before final output.

## Current recommended path

- Use `Q8A6_DEVL_utt` for the best measured final accuracy. It performs one same-model full-utterance refinement at Stop.
- Use `Q8A6_dual_preview` when faster finalization matters more than final accuracy; it leaves EOS refinement off.
- Start the browser console with `experiments.frost_dual_state_live_server`.

## Verified capability

- Full LibriSpeech (5,559 utterances): **5.2409%** stable streaming OASR WER and **2.0795%** DEVL-final OASR WER.
- Work-conserving 1× paced22 subset: **5.7416%** stable and **2.2329%** final OASR WER. All 22 clips had late feeds.
- DEVL-final transcripts match the archived same-model offline outputs on all 5,559 full-set utterances and all 22 paced clips.
- Preview and stable timings are model-clock measurements; they are not acoustic word-end latency.

## Constraints and non-goals

- One frozen model at inference; no training, second ASR model, or runtime teacher.
- ONNX Runtime 1.22.0, two threads, one encoder session at a time, memory-only graph construction.
- Localhost-only developer console; no authentication, multi-user serving, or production SLA.
- No official multi-domain Open ASR Leaderboard submission or rank.
- Preview text may change. Committed and final states are the stable outputs.
