# Full LibriSpeech Benchmark — Frost U24 Streaming (test-clean + test-other, full)

Date: 2026-12-19. Engine: repo head `523d42f` (Wave-10 P0 integration).
Harness: `experiments/full_libri_bench.py` (added in this commit). Summary JSON:
`results/libri_full_bench.json`. Empty-output diagnostic: `results/libri_full_bench_empty_fallback_diag.json`. Checkpoints: `%LOCALAPPDATA%\Temp\opencode\full_libri_bench_run\{test-clean,test-other}.jsonl`
(2,620 + 2,939 rows; resumable). Log: `%LOCALAPPDATA%\Temp\opencode\full_libri_bench.log`.

## Setup (fixed, no tuning on test)

- **Datasets (full official splits, parquet from `openslr/librispeech_asr` style):**
  `test-clean` = **2,620 utts / 19,452.5 s (5.403 h)**; `test-other` = **2,939 utts / 19,229.6 s (5.342 h)**;
  combined **5,559 utts / 10.745 h**.
- **Config:** default `U24` state-cached streaming — Q=16 core frames, A=24 lookahead (1.92 s), L=128, W=128;
  `graph_opts = linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask`; incremental greedy TDT; IOBinding on;
  **normalizer = `running` (causal Welford, live default — true streaming)**;
  `final_pass = off`, provisional off, structure off; **collapse detector Z1 + whole-file fallback active** (shipped default).
- **Mode:** true chunked streaming through `StatefulParakeetSession.feed_audio` (100 ms quanta internally),
  **unpaced** (processed as fast as compute allows, not wall-clock real time — standard research benchmarking).
- **Hardware:** Intel Core i3-1115G4 (2 cores / 4 threads), 8 GB RAM, no GPU, Windows; `threads=2`; int8 ONNX.
- **Scoring:** both normalizers — **Whisper `EnglishTextNormalizer`** (from `huggingface/open_asr_leaderboard`,
  vendored under `experiments/whisper_normalizer/`) and **`frost.wer`** (marks kept). Pooled WER = total word
  edits / total reference words; pooled CER over normalized characters; macro = unweighted mean per-utterance WER.
  Reported for the **effective output** (`text`, includes collapse fallback as shipped) and the **pure streaming
  pass** (`stream_text`, before any whole-file fallback).

## 1. Accuracy (full splits)

| Split | n | Audio | Output | Whisper pooled WER | Whisper CER | Whisper macro WER | frost pooled WER | frost CER | empty (norm.) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **test-clean** | 2,620 | 5.403 h | **effective (`text`)** | **2.915%** | **1.360%** | 3.743% | 3.385% | 1.612% | 9 |
| test-clean | 2,620 | 5.403 h | pure streaming (`stream_text`) | 3.672% | 2.123% | 4.180% | 4.143% | 2.376% | 9 |
| **test-other** | 2,939 | 5.342 h | **effective (`text`)** | **6.925%** | **4.046%** | 9.336% | 7.352% | 4.264% | 40 |
| test-other | 2,939 | 5.342 h | pure streaming (`stream_text`) | 7.222% | 4.345% | 9.495% | 7.648% | 4.566% | 40 |
| **combined** | **5,559** | **10.745 h** | **effective (`text`)** | **4.917%** | **2.681%** | 6.700% | 5.366% | 2.917% | 49 |
| combined | 5,559 | 10.745 h | pure streaming (`stream_text`) | 5.444% | 3.216% | 6.990% | 5.894% | 3.453% | 49 |

Word edit counts (Whisper normalizer, effective text): test-clean 1,545 / 53,000 ref words; test-other 3,659 /
52,841; combined 5,204 / 105,841. `empty (norm.)` = normalized hypothesis empty (raw-empty rows: 9 clean, 39 other = 48).

## 2. Speed / timing (unpaced full splits, threads=2)

| Split | Wall | e2e RTF | RTFx | enc RTF | dec RTF | Chunks | Chunk ms mean / p50 / p95 / max |
|---|---:|---:|---:|---:|---:|---:|---|
| test-clean | 42.3 min | 0.1306 | 7.66× | 0.1172 | 0.0031 | 16,493 | 138.2 / 139.6 / 197.4 / 1120.7 |
| test-other | 43.8 min | 0.1367 | 7.31× | 0.1251 | 0.0029 | 16,502 | 145.8 / 160.7 / 197.9 / 977.1 |
| **combined** | **86.2 min** | **0.1337** | **7.48×** | **0.1211** | **0.0030** | **32,995** | **142.0 / 145.7 / 197.7 / 1120.7** |

Total wall including model load + parsing = **89.2 min** for 10.745 h audio. The earlier ETA of ~85–100 min was accurate.
(The 48 hidden benchmark-note: full run is ~7.5× real-time on 2 CPU threads, so 5.4 h + 5.3 h audio takes ~1.5 h, not 10+ h.)

## 3. Collapse fallback & streaming stability

| Split | streaming rows | fallback_whole rows | fallback total elapsed | Z1 alerts (confirmed) | Z1 cancelled (normal blank tail) | fallback row edits: stream → final |
|---|---:|---:|---:|---:|---:|---|
| test-clean | 2,590 | **30** | 26.6 s | 30 | 485 | 417 → **16** (29 improved, 1 same, 0 worse) |
| test-other | 2,924 | **15** | 12.8 s | 15 | 484 | 179 → **22** |
| combined | 5,514 | **45** | 39.4 s | 45 | 969 | 596 → 38 |

Fallback cost over the whole corpus = 39.4 s (~0.001 RTF), and it improves WER from pure-stream 5.444% → 4.917%.

## 4. Issue found: empty outputs under causal `running` normalization

48 utterances produced **zero streaming tokens** and therefore an empty transcript (9 test-clean = 175 ref words,
0.33% of words; 39 test-other = 594 ref words, 1.12% of words). Z1 does not fire when no token was ever emitted
(needs ≥3 prior tokens), so these rows got no fallback. Sample check (6/6 clips: clean 91/344/2617, other 10/125/677):
switching the normalizer to `utterance` mode recovers all of them with normal transcripts; under `running` they
emit 0 tokens. Root-cause investigation of `RunningNormalizer` is pending.

**Diagnostic — whole-file fallback on those 48 empty rows** (ran `final_pass='always'` on them only, 48.4 s wall
for 296 s audio): all 48 fixed →
- test-clean WER 2.915% → **2.591%** (Δ −0.325 pp)
- test-other WER 6.925% → **5.852%** (Δ −1.073 pp)
- combined diagnostic ≈ **4.22%** (from 4.917%; weighted, exact per-split numbers above).
A "zero/low-token output at finish ⇒ whole-file fallback" safety guard is a small, high-value fix (cost only on
flagged rows, negligible corpus-wide).

## 5. Honest interpretation

- This is the **first full-set, dual-normalizer, streaming-conformant benchmark** of Frost U24. Full-set numbers
  are **worse than the earlier stride-sampled subsets** (60+30: 2.63/3.13; 180-clip: 2.46/3.31 with utterance-normalized
  harness), especially on **test-other (6.93% vs 3.13–3.31% subset)** — the earlier 30/60-clip other subsets were
  lucky/easy; full test-other exposes real streaming degradation under causal running norm plus 39 empty failures.
  Even **excluding** the 48 empties, diagnostic WER is ~2.59% clean / ~5.87% other (still well above offline).
- Reference points (published, full LibriSpeech, Whisper normalizer): offline Parakeet-TDT-0.6B-v2 is **1.69 / 3.19**
  (model card); trained streaming Parakeet-Unified-en-0.6B ~1.78 / 3.54 at 1.12 s lookahead; Frost at 1.92 s lookahead
  is currently **2.92 / 6.92** full-set (effective) / 2.59 / 5.85 with empty-fallback diagnostic — so full-set exposes
  a genuine gap to its own offline base and to trained streaming natives, consistent with the external assessments.
- Speed is strong and confirmed at scale: **0.1337 e2e RTF (7.48× real time, CPU 2 threads)**; chunk p95 198 ms vs
  1,280 ms cadence.
- Not yet leaderboard-submitted; no test-set tuning was performed (fixed U24 defaults).

## 6. Recommended next steps

1. **Fix the 48 empty-output failures** (zero-output guard fallback at finish and/or fix `RunningNormalizer` warmup);
   re-run full benchmark to get corrected full-set numbers (est. −0.3 pp clean, −1.1 pp other).
2. Investigate the full test-other streaming gap (2.9% vs offline 3.19→6.9%; running norm vs utterance norm /
   attention/cache behavior / long-tail errors); likely needs running-norm fix + possibly halo/robustness options,
   or a training-aware streaming adaptation.
3. Only after those fixes, run the Whisper-normalized full row for public comparison and consider multi-domain sets
   (Earnings-22/AMI) and leaderboard submission.
4. Keep checkpoint harness (`experiments/full_libri_bench.py`) for reproducible reruns (~90 min/split pair).
