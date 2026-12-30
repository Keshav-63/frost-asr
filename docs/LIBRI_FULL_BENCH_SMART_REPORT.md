# Full LibriSpeech — `final_pass="smart"` (test-clean + test-other, full)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-20. Engine: repo head `9df71e8` (U24, block-causal running normalizer,
exact relative-position trim, `final_pass="smart"`). Harness: `experiments/full_libri_bench.py`.
Summary JSON: `results/libri_full_bench_smart.json`.
Checkpoints: `%LOCALAPPDATA%\Temp\opencode\full_libri_bench_smart_v1\{test-clean,test-other}.jsonl`.
Logs: `%LOCALAPPDATA%\Temp\opencode\libri_full_bench_smart.log` (first process, crashed with a
transient NumPy `MemoryError` at test-other idx 318 after test-clean completed) and
`libri_full_bench_smart_resume1.log` (fresh-process resume from the checkpoint, completed test-other).

## Setup

- **Datasets (full official splits):** `test-clean` 2,620 utts / 19,452.5 s (5.403 h),
  `test-other` 2,939 utts / 19,229.6 s (5.342 h), combined **5,559 utts / 10.745 h**.
- **Config:** default `U24` state-cached streaming — Q=16 core, A=24 lookahead (1.92 s), L=128, W=128;
  `graph_opts = linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask`; incremental greedy TDT;
  IOBinding; normalizer `running` (block-causal Welford, U24 stock schedule); provisional off,
  structure off; Z1 collapse detector + whole-file fallback + zero-output guard active.
- **`final_pass="smart"`:** collapse-flagged / zero-output utterances always take the whole-file
  fallback. Otherwise a stop-time whole-file refinement runs iff the committed streaming text contains
  a digit **or** the utterance is at least 6.0 s long (`FINAL_PASS_AUTO_MIN_DUR_S`). The refinement is
  the same frozen model (single-shot encode + batch greedy TDT), applied only at `finish()`;
  `stream_text` (the pure 1-pass output) is unchanged.
- **Mode:** unpaced chunked streaming via `StatefulParakeetSession.feed_audio` (100 ms quanta), 2 CPU
  threads; Intel Core i3-1115G4 (2 cores / 4 threads), 8 GB RAM, no GPU, Windows; int8 ONNX.
- **Scoring:** Whisper `EnglishTextNormalizer` and `frost.wer`. The `finance_acronym_view` ITN was
  **not** applied to these benchmark hypotheses (it is a separate display view; it fires 0 times on
  LibriSpeech anyway).

## 1. Accuracy — full LibriSpeech

| Split | n | Audio | Output | Whisper pooled WER | Whisper CER | Whisper macro WER | frost pooled WER | frost CER | empty (norm.) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **test-clean** | 2,620 | 5.403 h | **effective (`text`)** | **1.726%** | **0.527%** | 2.149% | 1.982% | 0.565% | 0 |
| test-clean | 2,620 | 5.403 h | pure 1-pass (`stream_text`) | 2.436% | 1.174% | 2.580% | 2.820% | 1.366% | 0 |
| **test-other** | 2,939 | 5.342 h | **effective (`text`)** | **3.346%** | **1.289%** | 4.315% | 3.587% | 1.320% | 0 |
| test-other | 2,939 | 5.342 h | pure 1-pass (`stream_text`) | 3.885% | 1.730% | 4.638% | 4.219% | 1.851% | 0 |
| **combined** | **5,559** | **10.745 h** | **effective (`text`)** | **2.535%** | **0.902%** | 3.294% | 2.784% | 0.937% | 0 |
| combined | 5,559 | 10.745 h | pure 1-pass (`stream_text`) | 3.159% | 1.447% | 3.668% | 3.519% | 1.605% | 0 |

Whisper word edits (effective): clean **915 / 53,000**; other **1,768 / 52,841**; combined
**2,683 / 105,841**. Pure 1-pass edits: clean 1,291; other 2,053; combined 3,344 (identical to the
committed baseline row-for-row: **0 `stream_text` differences on all 5,559 utterances**).

### Comparison with the committed baseline (`final_pass="off"`, `results/libri_full_bench_fixed.json`)

| Split | Baseline effective WER / CER | `smart` effective WER / CER | Delta WER | Baseline frost WER | `smart` frost WER |
|---|---:|---:|---:|---:|---:|
| test-clean | 1.866% / 0.592% | **1.726% / 0.527%** | −0.140 pp | 2.252% | **1.982%** |
| test-other | 3.596% / 1.413% | **3.346% / 1.289%** | −0.250 pp | 3.932% | **3.587%** |
| **combined** | **2.730% / 0.996%** | **2.535% / 0.902%** | **−0.195 pp** | 3.091% | **2.784%** |

Combined Whisper word edits: 2,889 → **2,683** (−206 net edits, −7.1% of errors). CER −0.094 pp.
Macro WER: 3.434% → 3.294%.

### Where the gain comes from

- **Refined:** 2,470 / 5,559 utts (**44.4%** of utts; 7.410 h = **69.0%** of audio; clean 47.6% utts /
  71.9% audio, other 41.6% / 66.0%). Streaming-only rows are bit-identical to the baseline text.
- **Refinement vs the same run's own streaming text:** helped **274** utts (−388 edits), hurt
  **133** utts (+182 edits), neutral 2,063 → **net −206 edits**.
- **Gate breakdown:** digit-triggered rows are rare on LibriSpeech (30 utts, 0.8% audio, net +4
  edits); duration-only rows (≥ 6 s, no digit) are 2,440 utts (68.2% audio) and supply **net +202
  edits**. On earnings calls the digit gate is what rescues numbers/tickers; on read audiobooks the
  duration gate does the work.
- **Fallback rows:** unchanged. 31 utts (`fallback_whole`: 19 clean + 12 other), identical set and
  identical text vs baseline (0 help, 0 hurt), 32.5 s total. No new collapses, no fallback removed.
- **Empty hypotheses:** 0 (effective and pure). **Chunks:** 32,995 (16,493 clean + 16,502 other),
  identical to baseline.

## 2. Speed / timing

### Full-run summary (contaminated by host load — see clean windows below)

| Split | Wall (per-utt sum) | Total e2e RTF | Streaming-only RTF* | enc RTF | final-pass utts | final-pass time | final-pass share |
|---|---:|---:|---:|---:|---:|---:|---:|
| test-clean | 4,927.1 s (82.1 min) | 0.2533 | 0.1944 | 0.1784 | 1,247 | 1,145.3 s (19.1 min) | 23.2% |
| test-other | 4,531.6 s (75.5 min) | 0.2357 | 0.1859 | 0.1685 | 1,223 | 957.5 s (16.0 min) | 21.1% |
| **combined** | **9,458.7 s (157.6 min)** | **0.2445** | **0.1902** | **0.1735** | **2,470** | **2,102.8 s (35.0 min)** | **22.2%** |

\* Streaming-only RTF = (wall − `fallback_elapsed_s` of `final_pass_whole` rows) / audio; the 31-s
collapse-fallback time stays in wall time, matching the baseline convention.

**Why the full-run RTF is higher than the baseline (0.1460):** the run took 92 min + 77 min of wall
time on a shared machine and long stretches were CPU-starved by other host processes (a separate test
was running in the first process's window; later the desktop browser/CLI load slowed chunks ~30–50%).
Evidence from 250-utt slices of the checkpoint:

| Slice | enc RTF | streaming-only RTF | total RTF (incl. refinement) |
|---|---:|---:|---:|
| test-clean 0–249 | 0.1340 | 0.1459 | 0.1890 |
| test-clean 250–499 | 0.1345 | 0.1460 | 0.1953 |
| test-clean 500–749 (contended) | **0.4294** | **0.4584** | 0.6054 |
| test-other 250–499 (contended) | **0.2682** | **0.3007** | 0.3877 |
| test-other 750–999 | 0.1508 | 0.1670 | 0.2047 |
| test-other 1500–1749 | 0.1335 | 0.1455 | 0.1853 |
| test-other 2000–2249 | 0.1345 | 0.1455 | 0.1750 |
| test-other 2500–2749 | 0.1270 | 0.1382 | 0.1749 |
| test-other 2750–2939 | 0.1294 | 0.1398 | 0.1760 |

In the clean windows the streaming engine itself runs at **enc RTF 0.127–0.135, streaming-only e2e
RTF 0.138–0.146**, i.e. at or slightly faster than the baseline (enc 0.1339 / e2e 0.1460) — the
relative-position trim and the rest of the streaming path are intact. The reported full-run average
is inflated by the contended slices, not by a regression.

**Stop-time refinement cost:** 2,102.8 s over 7.410 h of refined audio = **0.0788 RTF of refined
audio** (and 0.0544 RTF over all audio); clean slices measure 0.057–0.061 RTF of refined audio. Adding
smart refinement to clean streaming therefore costs roughly **+0.04–0.05 RTF** on average for this
LibriSpeech gate mix — total ≈ **0.19–0.20 RTF** (~5× real time) on a quiet machine, versus ≈ 0.145
for strict streaming (`final_pass="off"`). This is the price of the −0.195 pp WER gain; the pure
1-pass streaming mode remains available at zero extra cost.

### Paired timing check (off vs smart, same process, alternating order)

120 utts (first 60 of test-clean + first 60 of test-other, 723.5 s audio, 0 fallbacks), one model load,
`threads=2`, per-utterance order alternated between `off` and `smart`
(`%LOCALAPPDATA%\Temp\opencode\paired_timing_result.json`):

| Mode | enc RTF | streaming-only RTF | total RTF | refined utts / audio | refinement time | refinement RTF (refined / all audio) |
|---|---:|---:|---:|---|---:|---|
| `off` | 0.1598 | 0.1775 | 0.1775 | — | 0 s | — |
| `smart` | 0.1659 | 0.1829 | 0.2256 | 42/120 utts (60.9% audio) | 30.9 s | 0.0701 / 0.0427 |

- The streaming portion is identical within noise (enc +3.8%, stream +3.0%; same graph, alternating
  order) — `smart` does not slow down the streaming pass.
- The stop-time refinement adds **+27.1% wall** on this subset (60.9% of audio refined; the full set
  refines 69.0% of audio, and its clean-slice refinement rate was 0.057–0.061 per refined audio-second
  vs 0.0701 here).
- Absolute RTFs in this check are higher than the previous day's baseline run (host load), so the
  paired ratio is the meaningful number: **smart total ≈ 1.25–1.30× streaming-only**, i.e. roughly
  +0.04–0.05 RTF on average at the full-set gate mix.

## 3. Stability / fallback

| Split | fallback_whole rows | fallback elapsed | Z1 alerts (confirmed) | Z1 cancelled (blank tails) | fallback-row text |
|---|---:|---:|---:|---:|---|
| test-clean | 19 | 16.8 s | 19 | 488 | unchanged vs baseline |
| test-other | 12 | 15.8 s | 12 | 490 | unchanged vs baseline |
| combined | **31** | **32.5 s** | 31 | 978 | unchanged vs baseline |

The 31 fallback utterances are 0.56% of utterances (0.129 h audio). Refined non-fallback rows never
change which utterances fall back. Zero empty outputs.

## 4. Honest interpretation

- **What this is:** the same frozen Parakeet-TDT-0.6B-v2 int8 weights, streamed with U24 state-cached
  conversion; the committed streaming pass is unchanged and pure 1-pass numbers are identical to the
  baseline (2.436 / 3.885 / 3.159% Whisper WER). `final_pass="smart"` adds a **stop-time second pass**
  on 44.4% of utterances (69.0% of audio): digits or ≥ 6 s. Effective WER falls from 2.730% to
  **2.535%** (−0.195 pp, CER 0.996 → 0.902%), with no new collapses, no changed fallbacks, and no
  empty outputs. That is a hybrid 2-pass/collapse-fallback metric, not a strict 1-pass number.
- **Strict 1-pass choice:** `final_pass="off"` (session/CLI default) + 31-utt fallback gives
  1.866 / 3.596 / 2.730% at e2e RTF 0.1460 (committed baseline). For the lowest latency/cost keep
  `off`; `smart` buys −0.195 pp combined WER at roughly +0.04–0.05 RTF average.
- **Timing caveat:** the full smart run's headline RTF (0.2445 total / 0.1902 streaming-only) is
  measured on a loaded host and is not directly comparable to the baseline's 0.1460; clean-window
  slices (0.138–0.146 streaming) and the paired check (smart/off total ratio 1.27) are the valid
  speed numbers.
- **Not official:** no multi-domain OASR / AA-WER v2.2 evaluation has been run; no leaderboard rank
  is claimed. Fine for LibriSpeech.

## 5. Reproduce

```powershell
# fresh checkpoint dir + out JSON (resume-safe; signature-guarded)
python experiments/full_libri_bench.py --threads 2 --final-pass smart `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\full_libri_bench_smart_v1" `
  --out-json results/libri_full_bench_smart.json --progress-every 50

# baseline (strict streaming + collapse fallback only)
python experiments/full_libri_bench.py --threads 2 --final-pass off `
  --ckpt-dir <fresh_dir> --out-json results/libri_full_bench_fixed.json
```

## 6. Artifacts

- `results/libri_full_bench_smart.json` — full summary (effective + pure streaming, both normalizers,
  timing, refinement counts, fallback counts).
- `%LOCALAPPDATA%\Temp\opencode\full_libri_bench_smart_v1\{test-clean,test-other}.jsonl` — per-utterance
  rows (ref, `stream_text`, `text`, `text_source`, timings, chunk ms, fallback info).
- `%LOCALAPPDATA%\Temp\opencode\libri_full_bench_smart.log`,
  `libri_full_bench_smart_resume1.log` — progress logs (first process + resume).
- `%LOCALAPPDATA%\Temp\opencode\paired_timing_result.json` — paired off/smart timing check.
- Baseline for diffs: `results/libri_full_bench_fixed.json` and
  `results/regression/libri_full_bench_v2/{test-clean,test-other}.jsonl.gz`.
