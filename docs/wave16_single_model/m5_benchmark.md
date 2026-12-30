# Wave-16 M5 — Single-Model Native Streaming Sibling Benchmark (Phase 4)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Generated: 2026-12-25T02:18:07+05:30 by `experiments/exp41_sibling_stream_bench.py report`.

Ground-truth CPU/RAM/WER benchmark of NVIDIA's single-model native streaming FastConformers (`nemotron-speech-streaming-en-0.6b` INT8 at 160 ms and 560 ms, `parakeet-unified-en-0.6b` streaming export) on this laptop, via `sherpa-onnx 2.0.4`, for apples-to-apples comparison against the measured `parakeet-tdt-0.6b-v2` (`U24` / `U24H14`) numbers.

## Apples-to-apples comparison table

WER columns are percentages (Whisper-proxy / `frost.wer`). `chunk_ms` = per `decode_stream` call (encoder chunk + greedy decoder + feature extract) p50 / p95 / max. RTF = `compute_rtf` = accept+decode compute / audio on the paced latency protocol (same definition as the U24 baseline rows).

| Config | chunk_ms p50 / p95 / max | RTF | TTFT p50 (s) | paced wall_lag p50 / p95 (s) | RSS load / peak (MiB) | Libri90 WER (Whisper / frost) | TV WER (Whisper / frost) | Earnings22 OASR pooled | Monsoon20 | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| U24 (parakeet-tdt-0.6b-v2, Q16/A24) | 186.0 / 312.5 / 1188.5 | 0.1763 | 3.391 | 2.585 / 3.284 | — | — | — | — | — | MEASURED (reference) |
| U24H14 (parakeet-tdt-0.6b-v2, H14) | 164.2 / 288.7 / 1251.0 | 0.1589 | 2.703 | 2.496 / 3.278 | — | — | — | — | — | MEASURED (reference) |
| nemotron-speech-streaming-en-0.6b (160 ms, INT8) | 131.8 / 198.4 / 477.1 | 0.8477 | 1.161 | 0.456 / 1.098 | 794.3 / 839.2 | 4.945% / 5.206% | 3.593% / 11.585% | NOT_RUN | NOT_MEASURED | MEASURED |
| nemotron-speech-streaming-en-0.6b (560 ms, INT8) | 124.3 / 144.5 / 193.0 | 0.2238 | 1.424 | 0.739 / 0.880 | 761.5 / 839.2 | 5.520% / 5.721% | 5.988% / 14.024% | NOT_RUN | NOT_MEASURED | MEASURED |
| parakeet-unified-en-0.6b (streaming 560 ms, INT8) | 396.6 / 578.7 / 905.3 | 2.4007 | — | — / — | 782.3 / 916.6 | 2.645% / 3.032% | 6.587% / 9.146% | NOT_RUN | NOT_MEASURED | MEASURED (no paced) |
| parakeet-unified-en-0.6b (streaming 240 ms, INT8, optional) | — | — | — | — | — | — | — | — | — | NOT_RUN |

Reference offline int8 anchor (`parakeet-tdt-0.6b-v2`, from the master plan): RTF `0.0634`, Libri90 Whisper WER `2.4471%`. `U24`/`U24H14` reference rows come from `results/paced_token_latency_u24.json` / `results/paced_token_latency_u24h14.json` (22 utterances = 12 canaries + first 10 Libri90 = 245.69 s, 100 ms feed, rate 1.0, 2 threads).

## Protocol definitions

- **chunk_ms**: wall time of one `rec.decode_stream(stream)` call, milliseconds; p50/p95/max are linear type-7 percentiles pooled over all decode calls of the stated dataset set. `chunk_ms` in the summary uses the paced `u24_paced22` run when present, otherwise the first measured unpaced dataset (`libri90` preferred).
- **RTF**: `compute_rtf = (accept_waveform + decode_stream + input_finished compute) / audio_s`; sleep/pacing is excluded. `e2e_rtf` includes pacing (= ~1.0+ when the model keeps up in real time).
- **Paced TTFT / wall_lag**: identical pacing to `paced_token_latency.py` (`u24_paced22`: 12 canaries + 10 Libri90 = 22 utts; the baseline JSON reports 245.69 s of raw-mel frames, exact-sample audio is 245.52 s; 100 ms feed quantum; absolute monotonic deadlines at rate 1.0; 2 threads). TTFT = first token visible wall time minus stream start (stream creation excluded). wall_lag = token visible wall time (after `decode_stream` + `get_result_all` return) minus the token's `sherpa-onnx` audio timestamp / rate. Percentiles pooled over tokens (TTFT over utterances).
- **RSS**: process working set in MiB from `psutil` (`rss_load` = after recognizer construction; `rss_peak` = `peak_wset` process-lifetime peak on Windows).
- **Libri90 / TV WER**: Whisper-proxy via `exp1a_lookahead.wer_counts` (vendored EnglishTextNormalizer) and `frost.wer.corpus_wer` (frost normalizer), fractions stored in JSON, shown as % here.
- **Earnings22 OASR**: 341 chunks / 6 parents (1.917 h audio); chunk hypotheses concatenated per parent_id and scored with `experiments/score_earnings22_official.py` (vendored Open ASR Leaderboard normalizer + `kaldialign` `merge_compounds=True`).
- **Monsoon20**: measured only if audio exists at `%LOCALAPPDATA%\Temp\opencode\monsoon` (`refs.json` + `*.wav`); otherwise `NOT_MEASURED` with the exact reason.

## Per-config detail

### nemotron-speech-streaming-en-0.6b (160 ms, INT8) (`results/wave16_m5_nemotron_160ms.json`)

- URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2` (463,945,198 bytes); archive sha256: `0ae73a41cd51599dc7cac9ac083d9d35de53d762ca45923505fde47a3751814b`; model_dir: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\m5_models\sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25`
- runtime: sherpa-onnx `2.0.4`, python `3.11.4`, threads `2`, load `3.72 s`, lock wait `0.00 s`, contention=False, RSS before/load/peak MiB `107.5` / `794.3` / `839.2`
- **libri90**: n=90 audio=626.76 s compute_rtf=0.8702 e2e_rtf=0.8688 chunk_ms p50/p95/max=135.4 / 172.3 / 873.8 Whisper WER=4.945% (86/1739) frost WER=5.206% (91/1748)
- **tv**: n=1 audio=43.37 s compute_rtf=0.8211 e2e_rtf=0.8213 chunk_ms p50/p95/max=128.9 / 154.4 / 215.5 Whisper WER=3.593% (6/167) frost WER=11.585% (19/164)
- **monsoon20**: `NOT_MEASURED` — Monsoon20 audio directory absent: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon
- **paced latency** (`u24_paced22`, n=22, audio=245.51 s, feed=100.0 ms, rate=1.0): TTFT p50/p95 = `1.161` / `1.665` s; wall_lag p50/p95 = `0.456` / `1.098` s; tokens=1290; compute_rtf=0.8477; e2e_rtf=1.0321; chunk_ms p50/p95/max=131.8 / 198.4 / 477.1; eos_finalize p50=0.000 s; late_feeds=1702, max_late=3.509 s
- cleanup: promoted=False, archive_deleted=True, model_dir_deleted=True
- notes: sherpa-onnx OnlineRecognizer.from_transducer greedy_search; 100 ms feed blocks; one checkpoint at a time; HeavyLock held for all inference; non-promoted dirs deleted after save

### nemotron-speech-streaming-en-0.6b (560 ms, INT8) (`results/wave16_m5_nemotron_560ms.json`)

- URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2` (463,945,051 bytes); archive sha256: `78e2b79fcf7271553a74402a76b771b09ea40117a39566a79f52235b23db6358`; model_dir: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\m5_models\sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25`
- runtime: sherpa-onnx `2.0.4`, python `3.11.4`, threads `2`, load `3.40 s`, lock wait `0.00 s`, contention=False, RSS before/load/peak MiB `76.8` / `761.5` / `839.2`
- **libri90**: n=90 audio=626.76 s compute_rtf=0.2603 e2e_rtf=0.2604 chunk_ms p50/p95/max=151.5 / 173.4 / 204.7 Whisper WER=5.520% (96/1739) frost WER=5.721% (100/1748)
- **tv**: n=1 audio=43.37 s compute_rtf=0.2758 e2e_rtf=0.2759 chunk_ms p50/p95/max=152.8 / 170.7 / 179.1 Whisper WER=5.988% (10/167) frost WER=14.024% (23/164)
- **monsoon20**: `NOT_MEASURED` — Monsoon20 audio directory absent: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon
- **paced latency** (`u24_paced22`, n=22, audio=245.51 s, feed=100.0 ms, rate=1.0): TTFT p50/p95 = `1.424` / `1.908` s; wall_lag p50/p95 = `0.739` / `0.880` s; tokens=1292; compute_rtf=0.2238; e2e_rtf=1.0038; chunk_ms p50/p95/max=124.3 / 144.5 / 193.0; eos_finalize p50=0.000 s; late_feeds=429, max_late=0.118 s
- cleanup: promoted=False, archive_deleted=True, model_dir_deleted=True
- notes: sherpa-onnx OnlineRecognizer.from_transducer greedy_search; 100 ms feed blocks; one checkpoint at a time; HeavyLock held for all inference; non-promoted dirs deleted after save

### parakeet-unified-en-0.6b (streaming 560 ms, INT8) (`results/wave16_m5_unified_560ms.json`)

- URL: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2` (501,360,769 bytes); archive sha256: `dd2c2698f102eafbf0ee54bdfd7cd842ec00fa6cf2475cbbb048887f794ff52e`; model_dir: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\m5_models\sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms`
- runtime: sherpa-onnx `2.0.4`, python `3.11.4`, threads `2`, load `2.61 s`, lock wait `0.00 s`, contention=False, RSS before/load/peak MiB `92.1` / `782.3` / `916.6`
- **libri90**: n=90 audio=626.76 s compute_rtf=2.3371 e2e_rtf=2.2714 chunk_ms p50/p95/max=396.6 / 578.7 / 905.3 Whisper WER=2.645% (46/1739) frost WER=3.032% (53/1748)
- **tv**: n=1 audio=43.37 s compute_rtf=3.3198 e2e_rtf=3.3071 chunk_ms p50/p95/max=551.2 / 599.0 / 1008.7 Whisper WER=6.587% (11/167) frost WER=9.146% (15/164)
- **monsoon20**: `NOT_MEASURED` — Monsoon20 audio directory absent: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon
- **paced latency**: `NOT_MEASURED` — paced latency not run
- cleanup: promoted=False, archive_deleted=True, model_dir_deleted=True
- notes: sherpa-onnx OnlineRecognizer.from_transducer greedy_search; 100 ms feed blocks; one checkpoint at a time; HeavyLock held for all inference; non-promoted dirs deleted after save

## Run status and blockers

- environment: lock `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\heavy_eval.lock` present=`False` mtime=`None` age_s=`None`; C: free=`2.639` GiB; sherpa-onnx metadata version=`2.0.4`
- **parakeet-unified-en-0.6b (streaming 240 ms, INT8, optional)** (`unified_240ms`): `NOT_RUN` — optional config not requested (e.g. --models unified:240ms)
- sherpa-onnx 2.0.4 is installed in this environment (the harness does not run pip install).
- Model archive URLs verified: 2026-12-23/24 HEAD 200 + Content-Length == expected on all 4 archives (GitHub release tag asr-models); archive bytes match the GitHub release asset sizes.

## Monsoon20

- `nemotron_160ms`: Monsoon20 audio directory absent: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon
- `nemotron_560ms`: Monsoon20 audio directory absent: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon
- `unified_560ms`: Monsoon20 audio directory absent: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\monsoon

## Verified model URLs

| Config | Archive | Bytes | URL |
|---|---|---:|---|
| nemotron_160ms | `sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2` | 463,945,198 | https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2 |
| nemotron_560ms | `sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2` | 463,945,051 | https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2 |
| unified_560ms | `sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2` | 501,360,769 | https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2 |
| unified_240ms | `sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms.tar.bz2` | 501,358,456 | https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-240ms.tar.bz2 |

URL verification: 2026-12-23/24 HEAD 200 + Content-Length == expected on all 4 archives (GitHub release tag asr-models).

## Exact commands

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
# plan / preflight only (no download, no inference):
python experiments/exp41_sibling_stream_bench.py plan --check-data
# full protocol, one checkpoint at a time (lock acquired inside; downloads inside lock):
python experiments/exp41_sibling_stream_bench.py run-all --models "nemotron:160ms,nemotron:560ms,unified:560ms" --datasets libri90,tv,earnings22,monsoon20 --paced-datasets u24_paced22 --threads 2 --lock-max-wait 3600
# minimal required run (Libri90 + TV accuracy, u24_paced22 latency for U24-comparable TTFT/lag/RTF):
python experiments/exp41_sibling_stream_bench.py run-all --models "nemotron:160ms,nemotron:560ms" --datasets libri90,tv --paced-datasets u24_paced22 --threads 2
# Earnings22 follow-up only (merges into the existing per-config JSON; non-promoted model deleted again):
python experiments/exp41_sibling_stream_bench.py run-all --models "nemotron:160ms,nemotron:560ms" --datasets earnings22 --paced-datasets none --threads 2
# regenerate this document from results/wave16_m5_*.json:
python experiments/exp41_sibling_stream_bench.py report
# pure unit tests:
python -m pytest -q tests/test_exp41_sibling_bench.py
```

## Tests

- `tests/test_exp41_sibling_bench.py`: pure config + metrics aggregation tests (no sherpa/ORT inference, no network, no heavy lock, no sleeps). Result: 70 passed in ~2.1 s on 2026-12-24 (pure config + metrics + fake-recognizer pipeline tests).

