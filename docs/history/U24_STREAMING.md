# FROST-ASR

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Training-free state-cached streaming inference for NVIDIA Parakeet-TDT-0.6B-v2 (int8 ONNX) on CPU.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../../LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-3776AB.svg?logo=python&logoColor=white)](../../pyproject.toml)
[![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime%20CPU-005CED.svg)](https://onnxruntime.ai/)
[![Tests](https://img.shields.io/badge/tests-162%20passed-brightgreen.svg)](../../tests/)

FROST-ASR converts the frozen offline **Parakeet-TDT-0.6B-v2** int8 encoder into a true **state-cached streaming encoder** by rewriting the ONNX graph in memory — **no fine-tuning, no retraining, and no modification of the original weights**. The result runs comfortably faster than real time on a 2-core laptop CPU and is designed for **live captions, dictation, and meeting notes** where final text arrives with roughly a 2–3 second trailing lag.

---

## Highlights

| | |
|---|---|
| **Base model** | NVIDIA Parakeet-TDT-0.6B-v2, int8 ONNX (24-layer FastConformer, 1024-d, 8 heads × 128, 80 ms encoder frames) |
| **Conversion** | In-memory ONNX graph surgery: per-layer KV cache, conv ring buffer, subsampling cache, relative-position cache, exact depthwise-conv rewrite, IOBinding |
| **Default config** | `U24` — Q=16 core frames (1.28 s), A=24 lookahead frames (1.92 s), L=128 left window, W=128 bounded KV cache |
| **Full LibriSpeech** | 5,559 utts / 10.745 h, Whisper WER clean / other / combined: pure 1-pass **2.436% / 3.885% / 3.159%**; streaming + collapse fallback **1.866% / 3.596% / 2.730%**; with stop-time `final_pass="smart"` **1.726% / 3.346% / 2.535%** |
| **Wave-14 online rescue** (`rescue="auto"` default in `from_pretrained`) | Confirmed collapses are replayed locally with mean conv-halo (no whole-file pass): **all 31/5,559 collapse utts recovered in-stream, 0 whole-file fallbacks** on real-audio sample282 + T1-A (31/31 rescued each; 0 changes on 696 distinct non-fallback utts); full-Libri projection streaming **3.1595% → 2.7343%** (−0.425 pp), effective **2.7296% → 2.7343%** (+0.005 pp, parity; fallback-assisted → pure streaming) |
| **Speed (CPU)** | streaming-only e2e RTF **0.146** (6.85× real time) baseline, enc 0.134; `final_pass="smart"` adds ~0.04–0.05 RTF on average (≈0.19–0.20 total); Intel i3-1115G4, 2 cores / 4 threads, 8 GB RAM, no GPU, 2 ORT threads |
| **Tests** | 162 passing (`python -m pytest tests -q`) |

Frost is intentionally benchmarked and reported conservatively:

- **Effective text** on the committed full runs includes the collapse-fallback safety net (31 of 5,559 utterances, 0.56%) and, when `final_pass="smart"` is enabled, a stop-time whole-file refinement on 44.4% of utterances (digits or ≥ 6 s; 69.0% of audio). **Pure 1-pass streaming** is always reported alongside it (2.436% / 3.885% / 3.159%). With wave-14 `rescue="auto"` those 31 collapses are recovered in-stream and the whole-file fallback count drops to 0 on validated subsets; full LibriSpeech has not yet been re-run with rescue (projection in [`docs/WAVE14_RESCUE_REPORT.md`](../../docs/WAVE14_RESCUE_REPORT.md)).
- **Not officially ranked** on the Hugging Face Open ASR Leaderboard (full multi-domain OASR evaluation has not been run).
- **Not a sub-500 ms voice-agent engine** — 1.92 s lookahead places it in the ~2–3 s trailing-lag tier. Its strongest claim is **accuracy per CPU cycle**, not the lowest latency.

See [`docs/RANKING_AFTER_FULL_LIBRI.md`](RANKING_U24_AFTER_FULL_LIBRI.md) for the full positioning analysis and [`docs/CHECKPOINT_STATE.md`](CHECKPOINT_STATE_2026-12-21.md) for the current verified checkpoint.

---

## Results

### Full LibriSpeech (`test-clean` + `test-other`, 5,559 utterances, 10.745 h)

Chunked streaming through `StatefulParakeetSession.feed_audio` (unpaced), `U24` defaults, causal block normalizer, collapse fallback active, 2 CPU threads. Text scoring uses Whisper's `EnglishTextNormalizer` (via the Hugging Face `open_asr_leaderboard` code) and `frost.wer`.

**Streaming + collapse fallback (`final_pass=off`, committed baseline, `results/libri_full_bench_fixed.json`):**

| Split | Utts | Audio | Effective WER | Effective CER | Pure 1-pass WER |
|---|---:|---:|---:|---:|---:|
| test-clean | 2,620 | 5.403 h | **1.866%** | 0.592% | 2.436% |
| test-other | 2,939 | 5.342 h | **3.596%** | 1.413% | 3.885% |
| **Combined** | **5,559** | **10.745 h** | **2.730%** | **0.996%** | **3.159%** |

- `frost.wer` normalizer on effective text: 2.252% / 3.932% / 3.091% (clean / other / combined).
- Timing: **e2e RTF 0.1460**, encoder RTF 0.1339, decoder RTF 0.0035; chunk latency mean/p50/p95 = 157.0 / 161.3 / 229.2 ms.
- Fallback: 31 utterances (`fallback_whole`, 19 clean + 12 other), 32.5 s total; **0 empty hypotheses**.
- An earlier run (2.915% / 6.925% / 4.917%) exposed a per-frame normalizer bug and 48 empty outputs; it is kept only for provenance in `results/libri_full_bench.json` and is **not** a baseline. The fix — block-causal aligned Welford normalization plus a zero-output guard — is the committed baseline (`c6c3419`).

**Stop-time smart refinement (`final_pass="smart"`, `results/libri_full_bench_smart.json`):** same streaming pass, plus a whole-file refinement at `finish()` when the streaming text contains a digit or the utterance is ≥ 6.0 s (44.4% of utterances / 69.0% of audio); collapse-flagged utts still use the fallback. Pure 1-pass `stream_text` is identical to the baseline on all 5,559 utterances.

| Split | Utts | Audio | `smart` effective WER | `smart` effective CER | Pure 1-pass WER |
|---|---:|---:|---:|---:|---:|
| test-clean | 2,620 | 5.403 h | **1.726%** | 0.527% | 2.436% |
| test-other | 2,939 | 5.342 h | **3.346%** | 1.289% | 3.885% |
| **Combined** | **5,559** | **10.745 h** | **2.535%** | **0.902%** | **3.159%** |

- vs baseline effective: **−0.140 / −0.250 / −0.195 pp** WER, **−0.094 pp** CER; Whisper edits 2,889 → 2,683 (−206 net; 274 utts helped, 133 hurt); `frost.wer` 1.982% / 3.587% / 2.784%; fallback set unchanged (31), 0 empty hypotheses.
- Cost: stop-time refinement adds ≈ **+0.04–0.05 RTF** on average (≈ +27% wall on a paired 120-utt check; 69% of audio refined); clean-window streaming-only e2e RTF 0.138–0.146 / enc 0.127–0.135. The full run's raw wall timing was inflated by host contention (total RTF 0.2445, streaming-only 0.1902) and is not directly comparable to the baseline's quiet 0.1460 — see [`docs/LIBRI_FULL_BENCH_SMART_REPORT.md`](../../docs/LIBRI_FULL_BENCH_SMART_REPORT.md) for clean slices and the paired timing check.

**Wave-14 online collapse rescue (`rescue="auto"`, in-stream local replay — full real run pending):** a confirmed Z1 collapse restores the snapshot 2 chunks before the first zero chunk and replays the already-received normalized mel with mean conv-halo for the rest of the utterance (escalating once to 4 chunks before the zero run if the replay still shows ≥3 zero-token chunks). No whole-file pass runs unless post-rescue validation fails.

- **Real-audio validation (sample282: 31 baseline collapse utts + 251 non-fallback utts; T1-A: 500-utt fixed-hash subset incl. the same 31 + 469 non-fallback; running normalizer):** 31/31 collapse utts rescued in both (30 one-stage, 1 two-stage `1630`), **0 whole-file fallbacks**, **0 rescues/false triggers on 696 distinct non-fallback utts** (all bit-identical to baseline). Whisper edits on the 31: pure streaming 478 → rescue 28 (fallback baseline 23); sample282 totals 10.105% pure → 2.501% rescue (vs 2.416% fallback-assisted effective; paired bootstrap Δ +0.084 pp, 95% CI [−0.034, +0.238] pp, sign test p = 0.69). T1-A: 7.260% pure → 2.887% rescue vs 2.838% fallback-assisted effective (+0.049 pp, 95% CI [−0.020, +0.136], p = 0.69; unweighted error-oversampled subset).
- **Full LibriSpeech projection (exact replacement of the same 31 keys in committed baseline totals):**

| Split (Whisper) | Baseline effective | Projected rescue streaming | Change |
|---|---:|---:|---:|
| test-clean | 1.8660% (989/53,000) | **1.8736%** (993/53,000) | +0.0075 pp |
| test-other | 3.5957% (1,900/52,841) | **3.5976%** (1,901/52,841) | +0.0019 pp |
| **Combined** | **2.7296%** (2,889/105,841) | **2.7343%** (2,894/105,841) | **+0.0047 pp** |
| Pure streaming (before) | 3.1595% (3,344/105,841) | **2.7343%** | **−0.4252 pp** |

- Cost: 5 snapshots × ~25 MB ≈ 125 MB peak during an utterance; local replay ≈ 13.6 s extra encoder time over the 31 utts' 463 s audio (~2.9% on those utts, ≈0.0004 encoder RTF corpus-wide). Details, T1-A validation and statistics: [`docs/WAVE14_RESCUE_REPORT.md`](../../docs/WAVE14_RESCUE_REPORT.md).

### Earnings22-Cleaned-AA-chunked (`ArtificialAnalysis/Earnings22-Cleaned-AA-chunked`)

341 chunks from 6 earnings calls (115.0 min audio), transcribed independently and concatenated per parent call by `chunk_index`, scored against the AA-cleaned parent transcripts. **Official-component scoring** uses the vendored `huggingface/open_asr_leaderboard@fc2f8dd5a42b` normalizer + evaluator (`merge_chunked_manifest`, `align_manifests` with `kaldialign` `merge_compounds=True`); `experiments/score_earnings22_official.py` → `results/earnings22_aa_rescue_official.json`. We report OASR pooled WER and AA-method audio-duration-weighted WER.

| Full Earnings22 run (341 chunks, 15,396 ref words) | OASR pooled WER | OASR duration-weighted | Legacy Whisper proxy | Fallback chunks |
|---|---:|---:|---:|---:|
| **U24 baseline (`rescue=off`, fallback)** | **7.645%** | **7.663%** | 8.061% | 64 |
| U24 baseline pure streaming (`stream_text`) | 8.496% | 8.519% | 8.879% | — |
| **U24 + `final_pass="digit"` (`rescue=off`, end-to-end)** | **7.184%** | **7.203%** | 7.521% | 64 (161/341 total passes; 54.6% audio) |
| U24 wave-14 rescue (`rescue=auto`, full run) | 7.762% | 7.792% | 8.164% | **20** |
| Same-model offline per-chunk (whole-file) | **7.281%** | **7.294%** | 7.573% | 0 |

- **New finance/long-chunk profile (`final_pass="digit"`, opt-in):** refines only digit-bearing streaming utterances (plus collapse fallback). Full end-to-end run (`results/earnings22_aa_digit_v1.json`, `earnings22_aa_digit_official.json`) gives **7.184% / 7.203% OASR** vs 7.645% / 7.663% baseline and beats always-refine 7.281%; text sources streaming 180 / digit-refined 97 / collapse-fallback 64. On full LibriSpeech stored rows digit-only is a safe no-op (30 utts, −4 edits); `smart` remains the Libri profile.
- **Stop-time text views:** applying `finance_acronym_view` + `ticker_consensus_view` + `chunk_boundary_view` to baseline chunk texts gives **7.573% / 7.590% OASR** (1166 edits, −11, no parent worse, 0 Libri fires). Combined digit+views not measured.

- **For Earnings22 effective accuracy keep `rescue="off"`** — baseline 7.645% pooled / 7.663% duration-weighted OASR, i.e. +0.36 pp pooled / +0.37 pp duration-weighted over its own offline per-chunk 7.281% / 7.294% in OASR terms (legacy Whisper proxy 8.061% vs offline 7.573%, +0.48 pp).
- **Wave-14 rescue full run (`results/earnings22_aa_rescue_v1.json`):** triggered on exactly the 64 baseline collapse chunks (0 false triggers); 44 accepted rescues (41 one-stage, 3 two-stage), 20 failed validation and fell back whole-file (trailing zero run 2–7). Fallbacks 64 → 20 and streaming error improves 8.496% → 7.762% OASR pooled, but **effective WER is +0.117 pp worse** (+0.129 pp duration-weighted) than the fallback baseline because rescued streaming output is less accurate than whole-file fallback on hard 20–30 s chunks (regression concentrated in parent `4474955`: 8.726% → 9.424%).
- Legacy Whisper-normalized proxy (previous method) is kept for continuity: baseline 8.061%, pure 8.885%, rescue 8.164%, offline 7.573%.
- **AA-WER v2.2 caveat:** AA publishes the cleaned corpus, chunking and duration-weighted methodology plus normalizer rules, but not the custom normalizer code. OASR official scoring on AA's cleaned corpus with AA's aggregation is the closest reproducible official-component result; it is **not** a verified/submitted AA-WER v2.2 leaderboard number. Full analysis: [`docs/EARNINGS22_AA_REPORT.md`](../../docs/EARNINGS22_AA_REPORT.md).

### Collapse research and opt-in conv-halo presets (wave 10–11)

Wave-11 traced the rare long-clip greedy-TDT blank-run collapse to a concrete mechanism: every streaming window zero-pads the four future taps of each layer's depthwise conv, and late-layer attention (L19–L20) can lock onto those corrupted tail-4 keys, causing under-emission and a predictor-state fixed point.

The fix is implemented as an **opt-in** graph option `conv_halo` (scalar `halo_scale` input; `0.0` is bit-exact legacy U24) with runner modes `none | mean | mean_tailgate` and presets `U20H`, `U22H`, `U24H` (tail-gated window-mean halo at A=20/22/24):

| Earnings22 full run (same 341 chunks) | Effective WER | Pure streaming WER | e2e RTF | Fallback chunks |
|---|---:|---:|---:|---:|
| `U24` baseline (default) | **8.061%** | 8.885% | 0.1556 | 64 |
| `U20H` | 8.258% | 8.570% | 0.1508 | 65 |
| `U22H` | 8.253% | **8.353%** | **0.1405** | 63 |

The halo presets clearly improve pure streaming and speed, but on Earnings22 effective accuracy is 0.19–0.20 pp worse than `U24` (much of the streaming gain lands on chunks that fallback replaces anyway, while halo drift on the remaining chunks costs a few edits). **Therefore `U24` remains the default**, and the halo presets remain opt-in for research and collapse-heavy domains. A full LibriSpeech run with a halo preset has not been run yet.

---

## Architecture

```
16 kHz audio
   │  StreamingLogMel (128-bin log-mel, 10 ms hop)
   ▼
Block-causal Welford normalizer (aligned blocks: 128, 192, 256, 320, then every 128 mel frames)
   │  normalized mel frames [128, n]
   ▼
StatefulParakeetEncoder  (ONE encoder ORT session, frozen int8 weights)
   │  window = Q core frames + A lookahead frames (U24: 16 + 24 = 40 frames = 3.2 s)
   │  carries: per-layer conv_state [1,1024,4] · per-layer KV cache (bounded W=128)
   │           raw-mel 8-frame cache · absolute position counter
   ▼
IncrementalTDT (carried predictor LSTM state, greedy TDT, blank=1024, 5 durations)
   │
   ├─ committed tokens / timestamps → text, structural view, exports
   ├─ optional display-only provisional stream (M8/U8, A=8) → earlier partial text
   └─ Z1 collapse detector → wave-14 local rewind + mean-halo replay rescue
        (snapshot at fz−2 / escalation fz−4; whole-file fallback + zero-output guard only as backup)
```

### What the graph surgery does

Starting from the unmodified `encoder.int8.onnx`, Frost applies, in memory only:

| Transform | Purpose |
|---|---|
| **Conv/subsampling cache** | Slices the pre-encoder output by `sub_start`, keeps 8 raw-mel frames of context, and carries a 4-frame depthwise-conv left cache per layer (`conv_state_k` → `conv_state_next_k`) |
| **All-layer KV cache** | Feeds cached past K/V per layer and returns `present_key_k` / `present_value_k`; bounded to the last `W` frames |
| **Exact graph opts** (`linpos_cache`, `linpos_pt`, `dw_exact`, `nomask`, `pre_nomask`) | All bit-exact with the reference graph: caches relative-position projections per `T_total`, rewrites int8 depthwise `ConvInteger` as exact integer-semantics float `Conv`, removes attention-mask nodes (when the mask is all-False), removes pre-encode padding-mask Muls (valid when `length == audio width`). Cuts encoder RTF from ~0.22 to ~0.17–0.13 on CPU with identical outputs |
| **IOBinding** | Preallocated double-buffered output OrtValues keyed by `(E, T_total)`; falls back to `session.run` on any failure |
| **`conv_halo`** (optional) | Replaces the 4-frame zero right pad of the depthwise conv with a scaled window-mean halo (`halo_scale` 0 = legacy zero pad; `1` = mean halo). Used by opt-in presets `U20H`, `U22H`, `U24H` |
| **`single_shot_encode`** | Whole-file single-shot encode on the same session, bit-exact with the original offline encoder (used by fallback / final pass) |

### Streaming session features

- **Block-causal aligned Welford normalizer** (`normalizer="running"`): zero added latency; blocks align with the first chunks of both U24 (320 mel) and provisional M8/U8 (192 mel); pending block flushed in `finish()`.
- **Collapse safety**: Z1 tail-cancelled detector alerts at the first speech-active zero-token chunk after ≥3 tokens. With wave-14 **online rescue** (`rescue="auto"`, default via `from_pretrained`, requires the auto-added `conv_halo` graph input) a confirmed alert is recovered in-stream: restore the snapshot 2 chunks before the first zero, replay received normalized mel with mean conv-halo for the rest of the utterance, and escalate once to 4 chunks before the zero run if the replay still shows ≥3 speech-active zero chunks. A whole-file single-shot fallback remains only as backup when post-rescue validation fails (trailing zero run ≥2 / finish rate belt / zero tokens); a zero-output guard catches non-silent utterances that stay blank from the start. Direct `StatefulParakeetSession(...)` without a halo-capable encoder resolves `auto` to `off`; the live server currently pins `rescue="off"` until its append-only UI reconciles retracted tokens.
- **Final pass** (`final_pass="off" | "auto" | "always" | "smart"`): optional whole-file refinement at utterance end. Session/CLI default `off`; live page default `auto` (when collapse-flagged or duration ≥ 6 s); `smart` refines when the streaming text has a digit or duration ≥ 6 s (plus collapse/zero-output fallback). On full LibriSpeech `smart` refines 44.4% of utts / 69.0% of audio and cuts effective WER 2.730% → 2.535%.
- **Provisional display stream** (`provisional_enabled=True`, M8 default / U8): a second A=8 stream on the same ORT encoder session produces dim partial text ~1.3 s earlier; committed tokens and final text are unchanged.
- **Structural view** (`structure_enabled=True`): streaming-safe paragraphs/headings/lists and txt/md/srt/vtt exports derived from committed tokens; raw transcription is unchanged.

---

## Quick start

### Requirements

- Python **3.11+** (Windows or Linux)
- CPU-only ONNX Runtime; no GPU required
- Core packages: `numpy`, `onnxruntime`, `onnx`
- CLI / app / benchmark extras: `soundfile`, `scipy` (live server resampling), `pyarrow` (LibriSpeech parquet benchmark), `pytest` (tests), `rapidfuzz` (optional fast scoring)

```bash
pip install numpy onnxruntime onnx soundfile scipy pyarrow pytest rapidfuzz
```

### Model files

Model weights are **not** included in this repository (git-ignored). Place the Parakeet-TDT-0.6B-v2 int8 ONNX export in:

```
models-native/parakeet06b-v2/
├── encoder.int8.onnx   # patched in memory at load time
├── decoder.int8.onnx
├── joiner.int8.onnx
└── tokens.txt
```

or point to another directory with `FROST_STATEFUL_MODEL_DIR` (or `FROST_06B_DIR`), or pass `--model-dir` to the CLI / live server.

### Run a 16 kHz mono WAV through the CLI

```bash
python experiments/stateful_stream_cli.py path/to/audio_16k.wav --threads 2 --no-realtime
```

Useful options:

```bash
# save a JSON run summary, structured view, and provisional display stream
python experiments/stateful_stream_cli.py audio.wav --threads 2 \
  --json run.json --structure --export-format all --provisional
```

Selecting another preset (for example the opt-in halo preset `U22H`) and a cache directory:

```bash
python experiments/stateful_stream_cli.py audio.wav --config U22H --threads 2 --cache-dir .cache/frost
```

`--config` accepts `U24` (default), `U20H`, `U22H`, `U24H`, `U20M`, `U24M`; `U16` is legacy/experimental and warns.

### Live microphone server

```bash
python experiments/stateful_live_server.py --port 8765 --threads 2 --cache-dir .cache/frost
# open http://127.0.0.1:8765/
```

The prototype serves a single active browser session with microphone capture (WebAudio worklet), file upload with paced playback, waveform display, provisional dim text, structural view/exports, and the final-pass UI. Use `--no-high-priority` to skip Windows `HIGH_PRIORITY_CLASS`; `--idle-ttl` controls session auto-finalize.

### Python API

```python
import numpy as np
import soundfile as sf
from frost.stream.stateful_encoder import StatefulParakeetSession

audio, sr = sf.read("audio_16k.wav", dtype="float32")   # 16 kHz mono
assert sr == 16000

session = StatefulParakeetSession.from_pretrained(
    normalizer="running",   # block-causal Welford; "utterance" for parity harnesses
    threads=2,
    final_pass="off",       # collapse rescue + zero-output guard stay active
    rescue="auto",          # wave-14 local rewind + mean-halo replay (default); "off" keeps fallback-only
)
session.reset()
session.feed_audio(np.asarray(audio, dtype=np.float32))
session.finish()
print(session.text)          # effective text (rescued streaming; fallback only if rescue failed)
print(session.stream_text)   # committed streaming text (equals text unless a stop-time final pass ran)
print(session.rescue_count)  # 0 = untouched single pass; 1-2 = local rewind rescues on this utterance
```

`StatefulParakeetSession.from_pretrained(..., config="U22H", conv_halo="mean_tailgate")` enables a halo preset; `graph_opts` controls the exact graph transforms (defaults to all bit-exact optimizations; pass `graph_opts=None` for the unoptimized 77-input reference graph). With default `rescue="auto"` the `conv_halo` graph option is added automatically so rescue chunks can feed `halo_scale=1.0`; non-rescued chunks still feed `0.0` and are bit-exact.

### Tests

```bash
python -m pytest tests -q
# 162 passed
```

Model-dependent tests use `tests/data/stateful_golden.npz` and `testing_video_english_16k.wav` and are skipped automatically when the model files are unavailable.

---

## Benchmarks

All benchmark harnesses write resumable per-utterance checkpoints and refuse to mix rows from different configs/halo modes via a `run_signature.json` guard in the checkpoint directory — use a fresh `--ckpt-dir` and `--out-json` per run.

```bash
# Full LibriSpeech, wave-14 default (rescue="auto": in-stream local rewind, 0 whole-file fallbacks)
python experiments/full_libri_bench.py --threads 2 --final-pass off --rescue auto \
  --libri-dir /path/to/librispeech_parquet \
  --ckpt-dir .cache/libri_rescue_ckpt --out-json results/libri_full_bench_rescue.json

# Full LibriSpeech, legacy baseline (fallback only, no rewind rescue; reproduces the committed 2.730% run)
python experiments/full_libri_bench.py --threads 2 --final-pass off --rescue off \
  --libri-dir /path/to/librispeech_parquet \
  --ckpt-dir .cache/libri_base_ckpt --out-json results/libri_full_bench_fixed.json

# Full LibriSpeech with stop-time smart refinement (digits or >= 6 s; 2.535% effective WER)
python experiments/full_libri_bench.py --threads 2 --final-pass smart \
  --libri-dir /path/to/librispeech_parquet \
  --ckpt-dir .cache/libri_smart_ckpt --out-json results/libri_full_bench_smart.json

# Earnings22-Cleaned-AA-chunked (downloads/caches audio + metadata on first run)
python experiments/earnings22_aa_bench.py --threads 2 --config U24 --rescue off \
  --ckpt-dir .cache/earn22_ckpt --out-json results/earnings22_aa_bench.json

# Official OASR / AA-methodology scoring (official OASR normalizer + kaldialign merge_compounds=True;
# OASR duration-weighted and pooled WER per parent). Requires kaldialign, num2words, datasets.
python experiments/score_earnings22_official.py \
  --chunks-jsonl baseline=results/regression/earnings22_aa_v1/chunks.jsonl.gz \
  --chunks-jsonl wave14_rescue="$env:LOCALAPPDATA\Temp\opencode\earnings22_aa_rescue_v1_ckpt\chunks.jsonl" \
  --out-json results/earnings22_aa_rescue_official.json

# Same-model offline whole-file per-chunk baseline on the same 341 chunks
python experiments/earnings22_aa_offline_baseline.py --threads 2
```

Timing on the reference machine (Intel Core i3-1115G4, 2 cores / 4 threads, 8 GB RAM, Windows, no GPU) is unpaced chunked streaming with `threads=2`; no real-time sleeping is included in benchmark wall time.

---

## Repository layout

```
frost/
  stream/stateful_encoder.py   core engine: graph surgery, LinPosCache, stateful encoder,
                               incremental greedy TDT, normalizers, collapse detector, session API
  stream/                      emitter/frontier/stale-display research modules
  frontend/                    streaming + offline mel frontend (Slaney 128-mel, 10 ms hop)
  view/                        structural view + lightweight ITN
  decode/                      experimental CTC/beam/hotword/LM decoders
  wer.py                       WER/CER utilities and normalizer
experiments/
  stateful_stream_cli.py       CLI demo
  stateful_live_server.py      live microphone web prototype (serves web_ui/)
  full_libri_bench.py          full LibriSpeech benchmark harness
  earnings22_aa_bench.py       Earnings22-Cleaned-AA-chunked harness
  earnings22_aa_offline_baseline.py  same-model offline baseline on the same chunks
  (other experiments and wave reports are kept for reproducibility)
tests/                         162 tests (fast unit tests + model/golden tests)
docs/                          benchmark reports, design notes, wave 9–14 research reports
results/                       committed benchmark summaries + per-utterance regression checkpoints
web_ui/                        browser page + audio worklet for the live server
```

Key documents:

- [`docs/CHECKPOINT_STATE.md`](CHECKPOINT_STATE_2026-12-21.md) — current defaults, baseline numbers, rollback
- [`docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md`](../../docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md) — complete project compendium (architecture, all waves, benchmarks, negative ledger, roadmap)
- [`docs/WAVE13_WORK_REPORT.md`](../../docs/WAVE13_WORK_REPORT.md) — 2026-12-22 Wave-13 sprint results (digit gate, text views, H04/H15/BO-CMVN/H01 outcomes)
- [`docs/LIBRI_FULL_BENCH_REPORT.md`](../../docs/LIBRI_FULL_BENCH_REPORT.md) — full LibriSpeech benchmark details (`final_pass=off` baseline)
- [`docs/LIBRI_FULL_BENCH_SMART_REPORT.md`](../../docs/LIBRI_FULL_BENCH_SMART_REPORT.md) — full LibriSpeech with `final_pass="smart"` (2.535% effective WER, timing caveats, paired check)
- [`docs/WAVE14_RESCUE_REPORT.md`](../../docs/WAVE14_RESCUE_REPORT.md) — wave-14 online collapse rescue (local rewind + conv-halo; real-audio validation, statistics, full-Libri projection)
- [`docs/RANKING_AFTER_FULL_LIBRI.md`](RANKING_U24_AFTER_FULL_LIBRI.md) — honest peer comparison and caveats
- [`docs/EARNINGS22_AA_REPORT.md`](../../docs/EARNINGS22_AA_REPORT.md) — Earnings22 AA-chunked results + offline baseline
- [`docs/WAVE10_HALO_REPORT.md`](../../docs/WAVE10_HALO_REPORT.md), [`docs/WAVE11_COLLAPSE_REPORT.md`](../../docs/WAVE11_COLLAPSE_REPORT.md), [`docs/WAVE11_TINY_REPORT.md`](../../docs/WAVE11_TINY_REPORT.md) — collapse root cause and halo research
- [`docs/WAVE11_KV_REPORT.md`](../../docs/WAVE11_KV_REPORT.md) — KV/memory/startup stack (validated, not yet integrated)

---

## Limitations and roadmap

- **Latency tier**: 1.92 s lookahead + 1.28 s core stride gives token lag p50/p95 ≈ 2.25 / 3.05 s; suitable for live captions, dictation, and meeting notes, not sub-500 ms voice-agent barge-in. Reducing lookahead below A=20 (`U16`) is unreliable (collapses on long clips).
- **Fallback rate**: the committed full LibriSpeech baseline used whole-file fallback on 31/5,559 (0.56%) utterances and Earnings22 on 64/341 chunks. Wave-14 online rescue recovers 31/31 collapse utts on real-audio validation with **0 whole-file fallbacks** (full-Libri run not yet re-executed); Earnings22 has not yet been run with rescue. Snapshots add ≈125 MB peak RSS and local replay ≈0.0004 encoder RTF corpus-wide. The opt-in conv-halo presets remain non-default (Earnings22 effective WER loss).
- **Collapse residual**: collapses are a joint encoder-state × greedy-TDT predictor-state trap; a small decoder-side blank-run guard is a promising complement to halo.
- **Memory/startup**: ~2.0–2.4 GB RSS and ~7–11 s cold build in memory on this machine. A validated stack (prebuilt cached ONNX, IOBinding 1-slot, trimmed position buffer, W96 left window) reaches ~1.70 GB and ~3 s but is not yet integrated.
- **Official evaluation**: full multi-domain Open ASR Leaderboard evaluation has not been run; no official rank is claimed.
- **Halo validation**: full LibriSpeech after-halo A/B and official AA-WER normalizer remain open.

---

## License

Apache License 2.0 — see [`LICENSE`](../../LICENSE). Model weights (NVIDIA Parakeet-TDT-0.6B-v2) are not part of this repository; refer to their upstream distribution and license.
