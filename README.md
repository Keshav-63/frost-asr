# Frost

Frost runs NVIDIA Parakeet-TDT-0.6B-v2 (INT8 ONNX) locally on CPU for streaming speech transcription. It keeps three outputs separate: a revisable preview, committed words, and an authoritative final transcript. The model is frozen and patched in memory at load time—no training or second ASR model is used.

The current recommended configuration is **`Q8A6_DEVL_utt`**. It gives the best measured accuracy on full LibriSpeech when final refinement at Stop is acceptable. **`Q8A6_dual_preview`** remains available for the faster preview without stop-time refinement.

## Quick start

Requirements: Python 3.11+, ONNX Runtime 1.22.0, and the local Parakeet model files.

```bash
pip install -e ".[app]"
```

Place the model files in a directory of your choice:

```text
parakeet06b-v2/
├── encoder.int8.onnx
├── decoder.int8.onnx
├── joiner.int8.onnx
└── tokens.txt
```

Start the local console from the repository root:

```powershell
python -m experiments.frost_dual_state_live_server `
  --port 8766 `
  --model-dir "path\to\parakeet06b-v2"
```

Open **http://127.0.0.1:8766/** in Chrome or Edge.

- **Recognition mode** defaults to **Best accuracy · DEVL final at stop** (`Q8A6_DEVL_utt`). Choose **Fast preview · no EOS refinement** (`Q8A6_dual_preview`) to compare.
- **Start microphone** captures live audio; **Stop** finalizes the utterance.
- **Play audio file** streams a local file at real-time pace.
- **Run interface demo** shows synthetic UI events only; it does not run ASR.
- The mode selector applies to the next microphone or file session and is locked while a session is active.

The server is loopback-only, uses one encoder session and two ONNX Runtime threads, and holds `heavy_eval.lock` while running. Stop it with **Ctrl+C**.

## Results

Full LibriSpeech `test-clean` + `test-other`, 5,559 utterances / 10.745 hours. WER uses the official Open ASR Leaderboard `EnglishTextNormalizer` and KaldiAlign `merge_compounds=True`.

| Split | Stable streaming WER | DEVL-final WER | DEVL-final CER* |
|---|---:|---:|---:|
| test-clean (2,620 utts) | 3.0094% | **1.3472%** | 0.5259% |
| test-other (2,939 utts) | 7.4790% | **2.8141%** | 1.3049% |
| **Combined (5,559 utts)** | **5.2409%** | **2.0795%** | **0.9081%** |

- DEVL-final edits: **2,201 / 105,841** words (1,846 substitutions, 167 deletions, 188 insertions).
- DEVL improved 1,718 utterances, worsened 195, and left 3,646 unchanged.
- Final empty outputs: **0**. Final loop-4-grams: **0**. Stable empty outputs: **3**.
- DEVL-final transcripts match the archived same-model offline outputs on **5,559 / 5,559** utterances.

On the work-conserving 1× paced22 subset (627 reference words; all 22 clips had late feeds):

| Output | OASR WER | OASR-normalized CER* |
|---|---:|---:|
| Stable streaming | 5.7416% | 3.9430% |
| DEVL-final | **2.2329%** | **1.0588%** |

Paced22 final transcripts match the same utterances in the full run on **22 / 22** clips.

\* OASR-normalized grapheme CER is a component diagnostic, not an official leaderboard column.

### Timing

- Corrected combined full-set compute RTF: **0.2670** (streaming **0.2006**; Stop-time EOS refinement adds **0.0664**).
- Paced22 EOS refinement: **722 ms p50 / 1,328 ms p95**.
- Preview lag is reported on the model clock, not against independently aligned acoustic word endings.
- 1,475 late feeds were recorded across the 22 paced clips. This is a work-conserving run, not proof of perfect deadline adherence on this host.

## How it works

1. Audio becomes log-mel frames and is normalized incrementally.
2. One frozen Parakeet encoder processes a small Q8 core with A6 lookahead frames, keeping bounded per-layer state.
3. Stable TDT decoding commits words. A speculative decode on the already-computed lookahead rows produces the revisable preview; it does not add an encoder pass.
4. With `Q8A6_DEVL_utt`, Stop runs one same-model full-utterance pass and replaces the final transcript. `Q8A6_dual_preview` skips that refinement.

The live server constructs its patched ONNX graph in memory; graph caching is disabled.

## Documentation

- [Live server and browser API](docs/frost_dual_state_preview/LIVE_SERVER.md)
- [Current verified checkpoint](docs/CHECKPOINT_STATE.md)
- [Full and locked evaluation results](docs/frost_dual_state_preview/FROST_Q8A6_EXECUTION_RESULTS.md)
- [Evaluation and timing contract](docs/EVALUATION.md)
- [What the results mean and do not mean](docs/RANKING_AFTER_FULL_LIBRI.md)
- [Developer handoff](docs/frost_dual_state_preview/FROST_AGENT_HANDOFF_PACK.md)
- [Historical U24 and research archive](docs/HISTORICAL.md)

## Tests

```bash
python -m pytest tests/test_frost_dual_state_live.py tests/test_frost_dual_state_preview.py -q
node --test tests/dual_state_live_error_harness.mjs
node --check web_ui/dual_state_live.js
```

The focused live/preview suite covers **37 Python tests** and **13 browser-harness scenarios**. Some repository-wide tests require Linux-only modules, external checkpoints, or local model files and are not part of this focused command.

## Limits

- **Stop latency:** `Q8A6_DEVL_utt` always performs full-utterance refinement at Stop. That improves final accuracy and makes Stop slower.
- **Streaming latency:** preview and stable timing use `model_clock`; no independent forced alignment has been run, so acoustic word-end latency is not claimed.
- **Real-time pacing:** paced22 is small and had late feeds on all clips. It does not establish production real-time guarantees.
- **Evaluation scope:** full LibriSpeech and the locked evaluation subsets are measured. Frost has not been submitted to the multi-domain Open ASR Leaderboard, and no official leaderboard rank is claimed.
- **Local tool:** the web console is a loopback developer tool with no authentication or multi-user isolation.

## License

Apache License 2.0. Model weights are not included; refer to NVIDIA's upstream Parakeet-TDT-0.6B-v2 distribution and license.
