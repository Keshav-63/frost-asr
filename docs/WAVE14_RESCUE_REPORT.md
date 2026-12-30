# Wave-14 — Online collapse rescue (local rewind + conv-halo quarantine)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-21. Engine: `frost/stream/stateful_encoder.py` (wave-14 changes on top of `4e376c5`).
Tests: **162 passed** (`python -m pytest tests -q`, 97 s on the reference machine).
Status: integrated, validated on real-audio running-normalizer subsets; full LibriSpeech has **not**
been re-run with rescue yet (only exact projections from the committed full baseline + the 31
collapse keys; see §4).

## 1. What was integrated

### API

- `StatefulParakeetSession.from_pretrained(..., rescue="auto" | "rewind" | "off")`, default **`auto`**.
  With `auto`/`rewind` (and an encoder built from `dw_exact`-enabled graph opts, which is the
  default) the `conv_halo` graph option is added automatically (102-input graph, +1 scalar
  `halo_scale`; `halo_scale=0.0` remains bit-exact zero-pad U24). `auto` resolves to `rewind`.
- Direct `StatefulParakeetSession(encoder, tdt, ...)` defaults to `rescue="auto"` too, but resolves
  to `off` unless the supplied encoder already has the `conv_halo` graph input. This keeps existing
  101-input callers/tests unchanged; the live server passes `rescue="off"` explicitly until its
  append-only commit UI can reconcile in-stream token retraction.
- `StepResult.rescued`, `StepResult.rescue_events`; session properties `rescue_enabled`, `rescued`,
  `rescue_count`, `rescue_events`. Sampled outputs stay `text_source="streaming"` (no whole-file
  replacement); `stream_text` is the final rescued committed timeline.
- `StatefulParakeetEncoder`: `set_chunk_halo_policy(fn)` (per-chunk `none|mean|mean_tailgate`),
  `snapshot_state()` / `restore_state()`, `finish(max_chunks=1)` for one-tail-chunk stepping.
  `IncrementalTDT` and `CollapseDetector` gained `snapshot_state()` / `restore_state()`.
- Benchmark harnesses (`experiments/full_libri_bench.py`, `earnings22_aa_bench.py`) gained
  `--rescue auto|off|rewind`, record `rescued/rescue_count/rescue_events`, include `rescue` in
  `run_signature.json`, and report rescued counts. CLI prints `[rescue]` events and summarizes the
  final timeline after a rescue.

### Online algorithm (one integrated streaming run; local replay only on triggered utts)

1. **First pass is unchanged zero-pad U24** (`halo_scale=0.0`). Chunks are driven one at a time
   from an utterance normalized-mel history (`_rescue_hist`); a lightweight copy-on-rebind snapshot
   (encoder caches + incremental TDT + detector + token/chunk counts; ~25 MB retained per snapshot)
   is captured before each chunk in a 5-entry ring (`RESCUE_SNAPSHOT_KEEP = 5`).
2. **Trigger — Z1 confirmed, online without future knowledge.** At the first speech-active
   zero-token chunk after ≥3 prior tokens, the existing Z1 detector raises a provisional alert; the
   snapshot at `fz − RESCUE_REWIND_BACK` (`2`) and the deep snapshot at `fz − RESCUE_DEEP_REWIND_BACK`
   (`4`, clamped to 0) are pinned. *(Trailing single blank chunks never confirm and therefore never
   trigger — no false rescues on normal blank tails.)* When a later speech-active chunk confirms the
   alert, the rescue runs.
3. **First rescue.** Restore the `fz − 2` snapshot; truncate tokens/chunks/detector/structure state
   to that point; replay the already-received normalized mel from that snapshot with **mean
   conv-halo** (`halo_scale=1.0`) for the rest of the utterance (`RESCUE_QUARANTINE_MODE = "mean"`,
   quarantine = rest); suppress further Z1 triggers on the rescued timeline.
4. **One-step escalation.** If the replay still emits `RESCUE_ESCALATE_ZERO_RUN = 3` consecutive
   speech-active zero-token chunks, a second (final) rescue restores the pinned deep snapshot
   (`run_start − 4`, clamped to 0) with mean halo for the rest. Maximum 2 rescues per utterance.
   `test-clean:1630` is the only sample282 utterance that needs this (first rescue `t0=2` re-collapses
   → escalation at chunk 6 to `t0=0` → 1 edit, equal to its whole-file fallback).
5. **Post-rescue validation at finish.** On a rescued timeline the Z1 interior-zero rule is replaced
   by hard checks: `ok = not (trailing speech-active zero run ≥ 2) and not (last-4-chunk token rate
   < 0.3 tok/s) and tokens > 0`. Passing → `collapse_alert=None`, `text_source="streaming"`, **no
   fallback**. Failing → synthetic `rescue_failed:<reason>` alert → the existing whole-file fallback
   runs as the last-resort backup (rare; 0 cases in the validation below).
6. **Side effects.** A committed rescue aborts the optional display-only provisional stream
   (`provisional_abort_reason="committed_rescue"`) and rebuilds the structural view from the
   rolled-back tokens. When a rescue happens inside one `feed_audio()`/`finish()` call, returned
   `StepResult.tokens/chunks` start from the earliest rolled-back position (`rescued=True`).

### Constants

| Constant | Value | Role |
|---|---:|---|
| `RESCUE_REWIND_BACK` | 2 | first rescue target = `max(0, fz − 2)` |
| `RESCUE_DEEP_REWIND_BACK` | 4 | escalation target = `max(0, zero_run_start − 4)` (pinned at alert time) |
| `RESCUE_ESCALATE_ZERO_RUN` | 3 | consecutive speech-active zero chunks in replay that arm escalation |
| `RESCUE_QUARANTINE_MODE` | `mean` | conv-halo mode on every replayed/quarantined chunk |
| `RESCUE_SNAPSHOT_KEEP` | 5 | snapshot ring size (≥ deep rewind + 1) |

## 2. Real-audio validation (running block-causal normalizer, raw LibriSpeech audio)

Harness: `%LOCALAPPDATA%\Temp\opencode\wave14_validate_282.py` (and `wave14_validate_31.py`),
session `StatefulParakeetSession.from_pretrained(config="U24", normalizer="running", threads=2,
final_pass="off", rescue="auto")`, one-shot `feed_audio(x)` + `finish()`. Whisper
`EnglishTextNormalizer`; edits = word Levenshtein against reference.

### sample282 — all 31 baseline collapse utterances + 251 non-fallback sample utterances

| Metric | Baseline (`final_pass=off`, fallback) | Wave-14 rescue (`rescue=auto`) |
|---|---:|---:|
| Whisper edits / 5,918 words | 143 (**2.416%**) effective; 598 (10.105%) pure | **148 (2.501%)** streaming rescued |
| Utterances rescued | — | **31 / 31** (30 single-stage, 1 two-stage `1630`) |
| Whole-file fallbacks | 31 | **0** |
| Rescues on the 251 non-fallback utts (false triggers) | — | **0** |
| Non-fallback utterances bit-identical to baseline text | — | **251 / 251** |
| `collapse_alert` at finish / `text_source != streaming` | — | **0 / 0** |

Per-utterance rescue edits on the 31 collapse keys (`base_pure → base_effective(fallback) → rescue`;
the 18 keys not listed have `base_pure > 0 → 0 → 0`):

| Key | base pure | base fallback | rescue | Note |
|---|---:|---:|---:|---|
| `test-clean:1805` | 7 | 0 | 3 | +3 vs fallback; interior single zero at chunk 7 |
| `test-other:2651` | 9 | 2 | 4 | +2; interior single zero at chunk 7 |
| `test-other:2065` | 16 | 2 | 3 | +1; 5.9 s, 5 chunks |
| `test-clean:972` | 10 | 0 | 1 | +1 |
| `test-other:199` | 5 | 5 | 4 | −1 vs fallback |
| `test-other:2602` | 8 | 3 | 2 | −1 vs fallback |
| `test-other:639` | 51 | 3 | 3 | 0 |
| `test-clean:1455` | 30 | 1 | 1 | fast-onset case |
| `test-clean:1467` | 33 | 1 | 1 | fast-onset case |
| `test-clean:1630` | 27 | 1 | 1 | **2-stage**: restart at 0 via escalation |
| `test-other:711` | 8 | 1 | 1 | 0 |
| `test-other:2228` | 16 | 1 | 1 | 0 |
| `test-other:2304` | 8 | 2 | 2 | 0 |
| `test-other:2702` | 9 | 1 | 1 | replay leaves 2 interior zero chunks, accepted by hard checks (text 1 edit) |
| other 17 keys (91, 294, 303, 657, 1261, 1297, 1317, 1383, 1438, 1463, 1531, 1593, 1790, 2603, 527, 622, 1959) | 241 | 0 | 0 | all clean rescues (0 edits) |

Totals: base pure 478 → base fallback 23 → rescue 28 edits on the 31 collapse keys. Rescue triggers:
first rescue source `z1_confirm` at `fz−2`; the only escalation source is
`z1_escalate` on `test-clean:1630` (`z1_confirm` at chunk 5/`fz=4`/`t0=2`, then `z1_escalate` at
chunk 6 → `t0=0`; final chunk tokens `[4,7,8,5,6,10,9,8,6,9,2]`).

**Chunked-feed equivalence:** feeding the same six representative clips (`87, 294, 1630, 2702, 199,
1790`) in 100 ms quanta (`feed_audio` 1,600 samples at a time, live-streaming pattern) produced
identical tokens/edits/rescue events to one-shot full-file feeding.

### T1-A — 500-utt fixed-hash subset (all 31 fallback utts + 2× error oversampling)

### Earnings22-Cleaned-AA-chunked — full wave-14 rescue run + official OASR scoring

Full 341-chunk / 6-parent / 115.0-min run with `rescue=auto` (`earnings22_aa_bench.py --rescue auto`,
`results/earnings22_aa_rescue_v1.json`), scored with OASR's official normalizer + kaldialign
`merge_compounds=True` alignment on AA's cleaned parent transcripts (`score_earnings22_official.py`,
`results/earnings22_aa_rescue_official.json`, official OASR normalizer files at commit
`fc2f8dd5a42b` vendored):

| Run | OASR pooled WER | OASR duration-weighted | Legacy Whisper proxy | Fallback chunks |
|---|---:|---:|---:|---:|
| Baseline U24 (`rescue=off`, fallback) | **7.645%** | **7.663%** | 8.061% | 64 |
| Baseline pure streaming | 8.496% | 8.519% | 8.879% | — |
| Wave-14 rescue (`rescue=auto`) | 7.762% | 7.792% | 8.164% | **20** |
| Same-model offline per-chunk | **7.281%** | **7.294%** | 7.573% | 0 |

- Rescue triggered on exactly the 64 baseline collapse chunks (0 false triggers); 44 accepted
  rescues (41 one-stage, 3 two-stage), 20 rescue failures fell back whole-file
  (`trailing_zero_run` 2–7). **Fallbacks 64 → 20; streaming error 8.496% → 7.762% OASR pooled**, but
  **effective WER is +0.117 pp worse** than the fallback baseline (+0.129 pp duration-weighted;
  legacy +0.103 pp) because rescue output is streaming-quality on hard 20–30 s chunks while
  whole-file fallback is more accurate; regression concentrated in parent `4474955` (8.73% → 9.42%
  OASR). For Earnings22 effective accuracy, keep `rescue="off"` (baseline 7.645% / 7.663%); use
  `rescue="auto"` only for fallback-free streaming.
- **AA-WER v2.2 caveat:** AA publishes the cleaned corpus and normalizer rules, not the custom
  normalizer code. The OASR official scorer on AA's cleaned corpus with AA's parent-call
  concatenation and duration weighting is the closest reproducible official-component result; it
  is not a verified AA-WER v2.2 submission number. Details: `docs/EARNINGS22_AA_REPORT.md`.

### T1-A — 500-utt fixed-hash subset (250 clean + 250 other; all 31 fallback utts + 2× error oversampling)

Same real-audio path (`rescue=auto`, `final_pass=off`, running normalizer). Unweighted (the subset
deliberately over-samples baseline errors, so these are not population WER estimates):

| Metric | Baseline (`final_pass=off`, fallback) | Wave-14 rescue |
|---|---:|---:|
| Whisper edits / 10,254 words | 292 (**2.838%**) effective; 747 (7.260%) pure | **297 (2.887%)** streaming rescued |
| test-clean (n=250) | 1.826% effective; 7.231% pure | **1.897%** |
| test-other (n=250) | 4.041% effective; 7.295% pure | **4.062%** |
| Collapse utts rescued | — | **31 / 31** (30 single-stage, 1 two-stage `1630`) |
| Whole-file fallbacks | 31 | **0** |
| Rescues / text changes on the 469 non-fallback utts | — | **0 / 0** (all 469 bit-identical to baseline) |

Paired analysis on T1-A: vs pure streaming Δ −4.374 pp, 95% bootstrap CI [−6.227, −2.675] pp,
improved 31 / worsened 0 / equal 469, sign test p = 9.3×10⁻¹⁰; vs fallback-assisted effective
Δ +0.049 pp, 95% CI [−0.020, +0.136] pp, improved 2 / worsened 4 / equal 494, p = 0.69. The
31 collapse utterances are the same keys with identical rescue edit counts as sample282
(23 → 28 edits). Across sample282 and T1-A, **696 distinct non-fallback utterances** were run
through the real audio path with **0 false rescues and 0 text differences**.

## 3. Statistical analysis (paired design; statistical-analysis skill workflow)

- **Primary paired analysis on sample282** (n = 282 utterances, 5,918 reference words; paired
  per-utterance word edits; nonparametric 10,000-resample paired bootstrap over utterances,
  seed 0, percentile 95% CI; exact two-sided sign test on discordant utterances):
  - **Rescue vs baseline pure streaming:** 598 → 148 edits (−450; 10.105% → 2.501%, **Δ −7.604 pp**,
    95% CI [−10.729, −4.821] pp); improved 31, worsened 0, equal 251; sign test **p = 9.3×10⁻¹⁰**.
  - **Rescue vs baseline effective (fallback-assisted):** 143 → 148 edits (+5; 2.416% → 2.501%,
    **Δ +0.084 pp**, 95% CI [−0.034, +0.238] pp); improved 2, worsened 4, equal 276; sign test
    **p = 0.69** → no detectable difference on the error-oversampled sample.
  - **Collapse subset only (n = 31):** 23 → 28 edits (Δ +5), bootstrap 95% CI on Δ edits
    [−2.0, +14.0].
  - **T1-A (n = 500, 10,254 words):** vs pure streaming Δ −4.374 pp, 95% CI [−6.227, −2.675] pp
    (improved 31 / worsened 0 / equal 469, p = 9.3×10⁻¹⁰); vs fallback-assisted effective Δ
    +0.049 pp, 95% CI [−0.020, +0.136] pp (improved 2 / worsened 4 / equal 494, p = 0.69). The
    identical 31 collapse keys account for all nonzero deltas.
- **Notes on assumptions:** edit counts are discrete, zero-inflated and paired by utterance; the
  tests are nonparametric (bootstrap / exact sign) so no normality or equal-variance assumption is
  made. sample282 is not a random sample (it over-samples baseline-error utterances), so its raw
  WERs are not population estimates; use the full-set projection below for LibriSpeech.
- **Sensitivity (full LibriSpeech n = 5,559 / 105,841 words, α = .05 two-sided, 80% power):** the
  observed per-utterance delta SD implies a minimum detectable corpus-WER effect of ≈ **1.12 pp**
  for streaming vs pure (observed −0.425 pp projected, far above the paired noise for those 31
  discordant utts) and ≈ **0.048 pp** for effective vs fallback parity (projected +0.0047 pp, well
  inside the equivalent zone). A 500-utt T1-style screen has correspondingly wider MDE; the 282
  sample's 95% CI already excludes a >0.24 pp effective loss on the enriched mix.

## 4. Full LibriSpeech projection (exact key replacement; full run not yet re-executed)

The 31 collapse utterances are the same keys in the committed full LibriSpeech baseline
(`results/regression/libri_full_bench_v2/`). Replacing only those 31 transcripts in the committed
full baseline totals (all other 5,528 utterances unchanged; the 251/251 non-fallback identity check
plus no-false-rescue and zero-pad bit-exactness support this):

| Split (Whisper) | Baseline effective edits / words | Projected rescue streaming edits / words | Baseline pure edits | Projected rescue streaming |
|---|---:|---:|---:|---:|
| test-clean (2,620) | 989 / 53,000 = **1.8660%** | **993 / 53,000 = 1.8736%** (+0.0075 pp) | 1,291 (2.4358%) | **1.8736%** |
| test-other (2,939) | 1,900 / 52,841 = **3.5957%** | **1,901 / 52,841 = 3.5976%** (+0.0019 pp) | 2,053 (3.8852%) | **3.5976%** |
| **Combined (5,559)** | **2,889 / 105,841 = 2.7296%** | **2,894 / 105,841 = 2.7343%** (+0.0047 pp) | 3,344 (3.1595%) | **2.7343%** (−0.4252 pp) |

- Whole-file fallback count: **31 → 0**; `text_source="fallback_whole"` never occurs on a rescue hit.
- The rescue streaming output becomes the effective output (no whole-file pass); with
  `final_pass="smart"` (stop-time refinement on digits or ≥6 s) the same 30 of 31 processed utts
  would be whole-file-refined at stop anyway, projecting ≈ **2.535–2.536%** effective WER (vs
  2.535% committed smart run) with 0 fallbacks.

## 5. Cost / memory

- **Snapshots:** 5 retained pre-chunk states × ~25 MB KV/conv arrays ≈ **125 MB peak RSS** during an
  utterance (copy-on-rebind references; freed on reset/eviction). Normalized-mel history is small
  (~5 KB per chunk; ~1.4 MB per 4 minutes of audio).
- **Replay compute:** only triggered utterances replay from `t0` to the current point (and the one
  escalation). Prototype timing on the 31 sample282 collapse utts: ≈ 13.6 s extra encoder time over
  463 s of their audio (~2.9% on those utts), i.e. **≈ 0.0004 encoder RTF corpus-wide** on LibriSpeech
  (equivalent to < 0.3% of encoder compute). Untriggered utterances pay only the per-chunk driver /
  snapshot bookkeeping (microseconds vs ~150 ms encoder chunk).
- **sample282 real-path wall:** 457.3 s for 2,207.5 s audio (RTF ≈ 0.207 including replay and host
  load; not a clean timing benchmark).

## 6. What improved / what got worse / limitations

**Improved**
- All **31/31** baseline collapse utterances recovered in-stream; **0 whole-file fallbacks**
  (`fallback_whole` count 31 → 0); 0 `collapse_alert` at finish; 0 empty outputs.
- Streaming errors on those 31 utts: **478 → 28 edits** (−94%); full-Libri streaming projection
  **3.1595% → 2.7343%** (−0.4252 pp); per-utt 1790/1455/1467/1630 etc. now 0–1 edits.
- Effective WER statistically unchanged vs the previous fallback-assisted baseline (+0.0047 pp
  projected; sample282 Δ +0.084 pp, 95% CI [−0.034, +0.238], p = 0.69), **without any whole-file
  second pass**; 251/251 non-fallback sample utts bit-identical; zero false triggers/rescues.
- Works identically with 100 ms chunked live-style feeding and one-shot feeding; 162 tests pass.

**Worse / trade-offs**
- Rescue output is streaming-quality, not whole-file-quality: +5 edits vs whole-file fallback on
  the 31 collapse utts (clean +4, other +1): `1805 +3`, `2651 +2`, `2065 +1`, `972 +1`, offset by
  `199 −1`, `2602 −1`. Effective WER is therefore parity, not a statistically significant gain.
- Adds ≈125 MB snapshot memory and local replay compute on triggered utts (~0.0004 enc RTF corpus
  average).
- `StatefulParakeetSession` direct constructor with an existing 101-input encoder resolves `auto` to
  `off`; users must use `from_pretrained` or add `conv_halo` to opt in. Live server keeps `rescue="off"`
  until UI token-retraction reconciliation lands.
- Rows are from sample282 + T1-A (500 utts incl. all 31 collapse keys) real-audio validation:
  **31/31 collapse utts rescued, 0 fallback, 0 changes on 696 distinct non-fallback utts**.
  **Full LibriSpeech has not been re-run** with rescue (user-gated). A full **Earnings22**
  run with rescue (341 chunks) was executed on 2026-12-21 and revealed a domain limitation:
  rescue triggered on exactly the 64 baseline collapse chunks (0 false triggers), 44 accepted /
  20 rescue-failed fallbacks (64→20), streaming improved 8.496%→7.762% OASR pooled, but effective
  WER regressed +0.117 pp vs the fallback baseline (7.645%→7.762%), so `rescue="off"` stays the
  better effective setting for Earnings22/OASR (see `docs/EARNINGS22_AA_REPORT.md`).
  No official OASR / AA-WER v2.2 submission evaluation has been done (AA's custom normalizer is
  not public).
- Stop-time `final_pass` still exists and remains an optional second pass; strict OASR use can set
  `final_pass="off"` and now gets fallback-free streaming with rescue.

## 7. Reproduce / artifacts

```powershell
# new unit + model tests
python -m pytest tests -q                         # 162 passed
# real-audio sample282 validation (expects parquet + cached conv_halo graph)
python "$env:LOCALAPPDATA\Temp\opencode\wave14_validate_282.py"
# paired stats
python "$env:LOCALAPPDATA\Temp\opencode\wave14_stats.py"
# full benchmark harness with rescue (default auto -> rewind)
python experiments/full_libri_bench.py --threads 2 --final-pass off --rescue auto `
  --ckpt-dir <fresh_dir> --out-json results/libri_full_bench.json
```

Artifacts: `%LOCALAPPDATA%\Temp\opencode\wave14_sample282_real.json` (+ per-utt rows
`wave14_sample282_real_rows.jsonl`), `wave14_t1A_real.json`, `wave14_stats.json`,
`wave14_validate_31_real.json`, `wave14_grid_hard.json`, `wave14_grid_all31_r4.json`,
`wave14_grid_h2702.json`, `wave14_grid_hard2.json`, `wave14_session_smoke*.json`.
Earnings22 full run: `results/earnings22_aa_rescue_v1.json`, checkpoint
`%LOCALAPPDATA%\Temp\opencode\earnings22_aa_rescue_v1_ckpt\chunks.jsonl`, log
`earnings22_aa_rescue_v1.log`; official OASR/AA-methodology scoring
`results/earnings22_aa_rescue_official.json` via `experiments/score_earnings22_official.py`.
Code/test changes: `frost/stream/stateful_encoder.py`, `tests/test_stateful_encoder.py`,
`experiments/full_libri_bench.py`, `experiments/earnings22_aa_bench.py`,
`experiments/stateful_live_server.py`, `experiments/stateful_stream_cli.py`,
`experiments/score_earnings22_official.py`, completed official vendored normalizer files under
`experiments/whisper_normalizer/normalizer/`.
