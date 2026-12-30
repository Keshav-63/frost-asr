# Full LibriSpeech Benchmark — Frost U24 Streaming (test-clean + test-other, full)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-19. Engine: repo head `c0027f7` (block-causal RunningNormalizer + zero-output
fallback guard; built on Wave-10 P0 `523d42f`). Harness: `experiments/full_libri_bench.py`.
Corrected summary JSON: `results/libri_full_bench_fixed.json`.
Pre-fix summary (buggy per-frame normalizer): `results/libri_full_bench.json`.
Checkpoints: `%LOCALAPPDATA%\Temp\opencode\full_libri_bench_run_v2\{test-clean,test-other}.jsonl`
(pre-fix run: `full_libri_bench_run\`). Logs: `%LOCALAPPDATA%\Temp\opencode\full_libri_bench_v2.log`
and `full_libri_bench.log`.

> **2026-12-21 wave-14 update:** online collapse rescue (`rescue="auto"`) is now integrated in
> `StatefulParakeetSession` (`from_pretrained` default). Real-audio validation rescued 31/31
> collapse utts with 0 whole-file fallbacks (sample282 + T1-A; 696 distinct non-fallback utts
> bit-identical, 0 false triggers); projected full-LibriSpeech streaming 3.1595% → 2.7343%,
> effective 2.7296% → 2.7343% (+0.0047 pp). Full set not yet re-run. See
> `docs/WAVE14_RESCUE_REPORT.md`.

> **2026-12-20 update:** this report covers the `final_pass=off` streaming + collapse-fallback
> baseline. The follow-up full run with stop-time `final_pass="smart"` (digits or ≥ 6 s) is in
> `docs/LIBRI_FULL_BENCH_SMART_REPORT.md` (`results/libri_full_bench_smart.json`): effective WER
> 1.726% / 3.346% / 2.535% (Whisper), pure 1-pass `stream_text` identical to this baseline
> (2.436% / 3.885% / 3.159%), same 31-utt fallback set.

## Setup (fixed, no tuning on test)

- **Datasets (full official splits):** `test-clean` **2,620 utts / 19,452.5 s (5.403 h)**,
  `test-other` **2,939 utts / 19,229.6 s (5.342 h)**, combined **5,559 utts / 10.745 h**.
- **Config:** default `U24` state-cached streaming — Q=16 core, A=24 lookahead (1.92 s), L=128, W=128;
  `graph_opts = linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask`; incremental greedy TDT;
  IOBinding on; **normalizer = `running` (causal block-causal Welford, live default)**;
  `final_pass = off`, provisional off, structure off; **Z1 collapse detector + whole-file fallback
  + zero-output guard active**.
- **Mode:** true chunked streaming through `StatefulParakeetSession.feed_audio` (100 ms quanta),
  **unpaced** (processed as fast as compute allows — standard research benchmarking).
- **Hardware:** Intel Core i3-1115G4 (2 cores / 4 threads), 8 GB RAM, no GPU, Windows; `threads=2`; int8 ONNX.
- **Scoring:** both **Whisper `EnglishTextNormalizer`** (vendored from `huggingface/open_asr_leaderboard`
  under `experiments/whisper_normalizer/`) and **`frost.wer`** (marks kept). Pooled WER = total word
  edits / total reference words; pooled CER on normalized characters; macro = mean per-utterance WER.

## 1. Accuracy — corrected run (block-causal normalizer + zero-output guard)

| Split | n | Audio | Output | Whisper pooled WER | Whisper CER | Whisper macro WER | frost pooled WER | frost CER | empty (norm.) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **test-clean** | 2,620 | 5.403 h | **effective (`text`)** | **1.866%** | **0.592%** | 2.264% | 2.252% | 0.783% | 0 |
| test-clean | 2,620 | 5.403 h | pure streaming (`stream_text`) | 2.436% | 1.174% | 2.580% | 2.820% | 1.366% | 0 |
| **test-other** | 2,939 | 5.342 h | **effective (`text`)** | **3.596%** | **1.413%** | 4.477% | 3.932% | 1.535% | 0 |
| test-other | 2,939 | 5.342 h | pure streaming (`stream_text`) | 3.885% | 1.730% | 4.638% | 4.219% | 1.851% | 0 |
| **combined** | **5,559** | **10.745 h** | **effective (`text`)** | **2.730%** | **0.996%** | 3.434% | 3.091% | 1.153% | 0 |
| combined | 5,559 | 10.745 h | pure streaming (`stream_text`) | 3.159% | 1.447% | 3.668% | 3.519% | 1.605% | 0 |

Whisper word edits (effective text): clean **989 / 53,000**; other **1,900 / 52,841**; combined
**2,889 / 105,841**.

### Pre-fix vs corrected (same full sets, Whisper effective text)

| Split | Pre-fix WER / CER (per-frame normalizer) | **Corrected WER / CER** | Δ WER | Pre-fix empties → corrected |
|---|---:|---:|---:|---:|
| test-clean | 2.915% / 1.360% | **1.866% / 0.592%** | **−1.049 pp** | 9 → **0** |
| test-other | 6.925% / 4.046% | **3.596% / 1.413%** | **−3.329 pp** | 39 → **0** |
| combined | 4.917% / 2.681% | **2.730% / 0.996%** | **−2.187 pp** | 48 → **0** |

Root cause of the pre-fix collapse: `RunningNormalizer` updated Welford **per frame, inclusive**, so
the first frame normalized to 0 and early frames had near-zero variance — OOD for a model trained
with per-feature utterance normalization; short Libri utterances never settled, causing broad WER
degradation and 48 clips emitting 0 tokens. Fixed by **block-causal aligned Welford** (block ends
128, 192, 256, 320, then every 128 mel frames — aligned to U24's 320-mel first window and M8/U8's
192-mel first window, **zero added latency**), plus the **zero-output guard** (whole-file fallback
for non-silent utterances with 0 streaming tokens). On a controlled 90-utt full-split sample:
running 3.11/5.22 → block-causal **2.66/2.56** (utterance-norm streaming 2.22/2.94; offline
whole-file int8 2.07/2.75).

## 2. Speed / timing — corrected run

| Split | Wall | e2e RTF | RTFx | enc RTF | dec RTF | Chunks | Chunk ms mean / p50 / p95 / max |
|---|---:|---:|---:|---:|---:|---:|---|
| test-clean | 42.7 min | 0.1316 | 7.60× | 0.1202 | 0.0030 | 16,493 | 141.8 / 145.4 / 196.3 / 775.3 |
| test-other | 51.5 min | 0.1606 | 6.23× | 0.1477 | 0.0040 | 16,502 | 172.2 / 174.6 / 260.5 / 2499.7 |
| **combined** | **94.1 min** | **0.1460** | **6.85×** | **0.1339** | **0.0035** | **32,995** | **157.0 / 161.3 / 229.2 / 2499.7** |

Total wall including model load + parsing = **97.7 min** for 10.745 h audio (host shared; test-other
slower than the pre-fix run due to machine load; p95 chunk 229 ms ≪ 1,280 ms cadence).

## 3. Collapse fallback / stability — corrected run

| Split | fallback_whole rows | fallback elapsed | Z1 alerts (confirmed) | Z1 cancelled (normal blank tails) | fallback-row edits: stream → final |
|---|---:|---:|---:|---:|---|
| test-clean | 19 | 16.8 s | 19 | 488 | stream 2.436% → final 1.866% |
| test-other | 12 | 15.8 s | 12 | 490 | stream 3.885% → final 3.596% |
| combined | **31** | **32.5 s** | 31 | 978 | **3.159% → 2.730%** |

Fallback cost = 32.5 s over 10.745 h (~0.0008 RTF). Zero empty normalized hypotheses.

## 4. Honest interpretation vs offline & SOTA

| System | LibriSpeech test-clean / other (Whisper normalizer, full-set unless noted) | Latency / hardware |
|---|---:|---|
| Offline Parakeet-TDT-0.6B-v2 (published) | 1.69 / 3.19 | offline |
| **Frost U24 streaming effective (this run, full-set)** | **1.866 / 3.596** | 1.92 s lookahead + 1.28 s chunk; CPU 2 threads; e2e RTF 0.146; lag p50 2.25 / p95 3.05 s |
| Frost U24 pure streaming (before collapse fallback) | 2.436 / 3.885 | same |
| Trained streaming Parakeet-Unified-en-0.6B (published) | 1.78 / 3.54 @1.12 s lookahead | GPU |
| Trained Nemotron-Speech-Streaming EN 0.6B (published) | 2.32 / 4.84 @1.12 s; 2.56 / 5.57 @0.16 s | GPU |

- Full-set accuracy is now **close to the published offline Parakeet reference** (+0.18 pp clean /
  +0.41 pp other effective) and in the **same ballpark as trained streaming Parakeet-Unified**
  (1.78/3.54 @1.12 s) — with zero retraining and 2 CPU threads, though at longer lookahead
  (1.92 s vs 1.12 s) and higher CPU latency/memory.
- Pre-fix full-set numbers (2.92/6.93) were dominated by the normalizer bug; subsets were also
  flattering, so full-set runs are now the only numbers to cite.
- Still not an official leaderboard submission; no multi-domain evaluation yet; latency remains
  the main product gap.

## 5. Reproduce

```powershell
python experiments\full_libri_bench.py --threads 2 \
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\full_libri_bench_run_v2" \
  --out-json results\libri_full_bench_fixed.json
```
