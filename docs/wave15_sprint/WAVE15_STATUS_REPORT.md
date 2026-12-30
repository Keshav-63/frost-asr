# FROST-ASR — Next-Frontier execution status (for external research review)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Snapshot: 2026-12-23, HEAD `3ff530b2c617a603b6dab7583186e9352b903c90` (main, pushed).
Blueprint: `docs/FROST_NEXT_FRONTIER_RESEARCH_PLAN.md`. Detailed reports: `docs/wave15_sprint/*.md`.
Everything below is **training-free** on the frozen Parakeet-TDT-0.6B-v2 **int8** checkpoint, single
laptop (i3-1115G4, 2 ORT threads, 8 GB RAM), serialized `heavy_eval.lock`. No fine-tuning anywhere.

**Labels:** MEASURED = produced by a named run with a results JSON; DERIVED = arithmetic on measured
numbers; HYPOTHESIS = not yet measured. WER scorers are never mixed: **Whisper-proxy** (legacy),
**OASR-component** (official normalizer/alignment, *not* a leaderboard submission), **frost.wer**,
**AA-duration-weighted** (Earnings22 companion).

---

## 1. Plan coverage at a glance

| Plan block | Status | One-line outcome |
|---|---|---|
| **Phase 0** (Tasks 0.1–0.5) | **5/5 DONE** | All baselines locked; full-Libri offline int8 anchor + rescue validation + 282-test checkpoint |
| **Phase 1** (Exp 1A–1D) | **~70%** | MT-KV committed spine **bit-exact vs U24 (192/192 rows)**; speed goal NOT met (RTF 0.454 vs ~0.19); RelPos cache −25% MT-KV wall; Exp 1C policy coded, untuned |
| **Phase 2** (Exp 2A–2E) | **~70%** | 2A killed; 2B diagnostic; 2C transforms coded (accuracy eval pending, Mean-KV BLOCKED); 2D not started; 2E done — **H14 is the accuracy win** |
| **Phase 3** (Exp 3A–3E) | **Exp 3A done, rest not started** | Q32/A96 best streaming point, but exact-cone hidden gate FAILS everywhere |
| **Phase 4** (4A–4D) | **0%** | Not started |
| **Phase 5** (Track B) | **0%** | Not started (fenced, by design last) |

Pending explicit user gate: **full-Libri H14 validation run** (paused for user disk cleanup/permission).

---

## 2. Phase 0 — exact results

### Task 0.1 — Earnings22 (official OASR components, MEASURED)
| Run | pooled / dw WER | edits |
|---|---|---|
| baseline | 7.645 / 7.663% | 1177 |
| `final_pass=digit` | 7.184 / 7.203% | 1106 |
| **digit + acronym/ticker/boundary views** | **7.112 / 7.130%** | **1095** |

No parent worse; views fire on 12 chunks (3 acronym/8 ticker/1 boundary). Legacy proxy 7.450%.
Paired timing (40 chunks × 2 reps, 80 pairs): **digit costs +719.4 ms/chunk mean (+22.66% wall)**,
RTF off 0.15781 → digit 0.19356; digit transcripts identical to archived bench.
Files: `results/earnings22_digit_bench.json`, `results/earnings22_digit_official.json`,
`results/earnings22_digit_views_official.json`, `results/earnings22_digit_paired_timing.json`.

### Task 0.2 — TRUE same-model int8 offline ceiling, full LibriSpeech (MEASURED)
5,559/5,559 utts verified (2,620 clean + 2,939 other), 10.745 h, `single_shot_encode` + `batch_tdt`,
utterance norm, 0 fallbacks, 0 empty hyps. **RTF 0.0634** (15.77× real time; enc 0.0581/dec 0.0035).
| Split | Whisper-proxy WER / CER | frost.wer | OASR-component WER (I/D/S) |
|---|---|---|---|
| test-clean | **1.6943% / 0.5070%** (898/53,000) | 1.9409% | **1.3472%** (55/66/593) |
| test-other | **3.2021% / 1.1910%** (1692/52,841) | 3.4137% | **2.8141%** (133/101/1253) |
| combined | **2.4471% / 0.8434%** (2590/105,841) | 2.6766% | **2.0795%** (188/167/1846) |

Matches NVIDIA's published fp32 card (1.69/3.19%) within noise (DERIVED +0.004/+0.012 pp) → **no
measurable int8 penalty**. Track A gaps to this anchor (DERIVED, Whisper-proxy): pure 3.1595%
= +0.7124 pp; effective 2.7296% = +0.2825 pp; smart 2.5349% = +0.0879 pp.
Files: `results/libri_full_offline_int8.json`, `results/libri_full_offline_int8_verify.json`,
`experiments/offline_libri_bench.py`.

### Task 0.3 — clean pytest checkpoint
**184 passed** (initial) → 282 passed (mid-sprint) → **321 passed in 187.94 s** (final 2026-12-23
re-check across all suites incl. paced, H14, Exp3A; log `wave15/pytest_final.log`).

### Task 0.4 / O-01 — full-Libri `rescue=auto` + free feature dump (MEASURED, all gates PASS)
Combined **Whisper effective 2.73429%** (2894/105,841; clean 1.87% / other 3.60%), frost 3.0949%,
RTF 0.19374 streaming-only, **0 whole-file fallbacks**, 31 rescued utts / 32 events, pure==effective.
- fallbacks 0 ≤ 1; effective ≤ 2.75% and exactly the 2.7343% projection;
- **0 regressions on all 5,528 non-fallback utts** (0 text diffs vs archived baseline; +5 edits net
  only on the 31 previously-fallback utts, +0.0047 pp).
- **Feature dump: 32,995 chunk rows** (13 MB JSONL, temp) with real `n_tok`, `raw_mel_max_db`,
  `final_frame_norm_mean`, `joiner_p_blank_mean`, `token_logprob_mean/min` from existing logits
  (0 extra ORT calls; default-off bit-identical; 9 tests).
Files: `results/libri_full_rescue.json`, `results/libri_full_rescue_verify.json`,
`frost/stream/feature_dump.py`, `docs/wave15_sprint/task04_libri_rescue.md`.

### Task 0.5 — normalizer generalization
`RunningNormalizer.set_encoder_geometry` for any (Q,A) with bit-exact legacy schedules;
read-only `preview_normalize` + `stats_snapshot` (5 tests). File: `frost/stream/stateful_encoder.py`.

---

## 3. Phase 1 — exact results

### Exp 1A — lookahead-row speculative decode, WER(h) (MEASURED)
Libri90 (1,739 ref words): committed spine **2.5302%**; WER(h): h0 15.64 / h2 14.95 / h4 18.17 /
h6 **16.73** / h8 12.65 / h12 7.53 / h16 **5.06** / h20 3.28 / h23 2.93.
- **Pre-registered h=6 free-preview gate: NO-GO** (16.73% ≫ 5.5%); h=16 is earliest ≤5.5% horizon.
- Speculative decode cost **5.61 ms/chunk** mean (941 chunks). Token survival (pooled 121 rows):
  h6 0.800, h12 0.985, h20 0.990.
Files: `results/exp1a_lookahead.json`, `results/exp1a_lookahead_by_dataset.json`,
`docs/wave15_sprint/exp1a_results.md`.

### Exp 1B — MT-KV (MEASURED parity, speed gate NOT met)
- **Committed spine bit-exact vs U24 on 192/192 utterances** (12 canaries + Libri90 default and
  single-max runs): maxabs 0.0, 0 token diffs, Libri90 spine WER **2.5302% = U24**.
- Unoptimized prototype: **RTF 0.6093** on Libri90 (~3× U24's ~0.19); probes = 75% of encoder time.
- With `relpos_single_max=True`: **RTF 0.45436 (−25.4%)**, probe RTF −30.7%, tick ms −24.9%,
  parity still exact; peak RSS +134 MB. Remaining overhead is probe re-encode, not position math.
- **Not measured:** MT-KV TTFT/mutable-lag paced clocks; `mutable_wer_by_h` unsettled.
Files: `results/mtkv_canaries.json`, `results/mtkv_libri90.json`,
`results/mtkv_libri90_single_max.json`, `docs/wave15_sprint/mtkv_results.md`,
`docs/wave15_sprint/mtkv_single_max_results.md`.

### Exp 1C — anti-flicker policy (code only)
`frost/stream/local_agreement.py`: LA-k progressive commits, holdback, no-uncommit, rewrite
budgets, spine passthrough, SpineConflictError; **23 tests**. Parameters (k=2, holdback=1,
rewrite budgets) are **HYPOTHESIS** until tuned on real previews.

### Exp 1D.1 — RelPos single-max slice (MEASURED, ORT PASS)
- Pure math: exact for all T_total ≥ 8 (4,512/4,515 geometries); **real DQL-lattice mismatch at
  T=6/7** (maxabs 0.3763) — never used by MT-KV (first probe T=10). 6 + 8 unit tests.
- ORT gate: **726/726 chunks bit-exact** (MT-KV + U24 shapes), 0 token diffs;
  **460/461 prefix misses eliminated (99.78%)**, prefix compute 19,079.9 → 57.4 ms;
  wall −8.58% on probe-heavy routes. T=6/7 not exercised in ORT.
Files: `frost/stream/relpos_slice_cache.py`, `results/exp1d_relpos_parity.json`,
`experiments/exp1d_parity.py`.

---

## 4. Phase 2 — exact results

### Exp 2A — tail pads: **KILL (pre-registered, full 129-utt set)**
All 8 variants (floor_const p4–24, exp_fade p8/16, norm_zero p8/16) have h6 WER worse or within
±0.2 pp (best −0.51 pp, worst −1.72 pp), flicker worse, longer pads add probe collapses (0→3);
one early-EOS surge +16.1%. Committed spine bit-exact vs control on all 129 rows.
File: `results/exp2a_tailpad.json`.

### Exp 2B — pad zoo at A=6: DIAGNOSTIC
`window_mean` h6 **7.4163%** vs `zero_pad` **8.0494%** (mean-halo +0.633 pp better tokens, but more
speech-active blank ticks 145 vs 127). U24 parity 258/258 exact. `reflect_pad`, `damped_repeat`,
`halo_mask_tail4_l18_23`, per-layer halo variants: **BLOCKED** with exact graph-structural reasons.
File: `results/exp2b_pad_zoo.json`.

### Exp 2C — future-mass surgery (code + pure math; accuracy NOT measured)
Working in-memory ONNX transforms: **tail-4 logit penalty (L18–23)** and **late-layer temperature
(L19–20)** with scalar bypasses; **virtual Mean-KV explicitly BLOCKED** (no rel-pos logit defined
for a virtual key; appending to present_key/value would poison cached T_total). 14 pure tests.
File: `experiments/exp2c_future_mass.py`.

### Exp 2D — Track A+ closed-form calibration: **not started** (fenced).

### Exp 2E — tiny-Q negative control + H14 (MEASURED)
| Arm | WER | collapse rate |
|---|---|---|
| Q4/A4 zero | 82.94% | 11/12 |
| Q4/A4 halo | 19.63% | 12/12 |
| Q4/A6 zero | 51.64% | 11/12 |
| Q4/A6 halo | 19.86% | 12/12 |
| Q8/A6 zero | 41.59% | 9/12 |
| Q8/A6 halo | 7.94% | 5/12 |
| MT-KV A6 h=6 probe | 27.57% | 4/12 |

Poison controls behave as designed; mean-halo rescues tokens but not collapse tails.
**H14 (chunk-0 Q16/A16 + mean-halo → steady Q16/A24 zero-pad):**
| Corpus | H14 WER | collapses | baseline |
|---|---|---|---|
| canaries | 2.8037% | 2/12 (0 kill-key events) | MT-KV/U24 canary spine 22.196% |
| long-47 | **2.4185%** | **1/47** | collapse-stress set |
| **Libri90** | **2.3577%** | **0/90 (PASS)** | **U24 2.5302% (41 vs 44 edits)** |

**First configuration more accurate than U24 on Libri90.** Now integrated as opt-in
`STREAM_CONFIGS["U24H14"]` (7 preset tests + 21 targeted; default U24 unchanged).
Files: `results/exp2e_*.json`, `docs/wave15_sprint/h14_results.md`,
`docs/wave15_sprint/h14_integration.md`.

---

## 5. Phase 3 — Exp 3A exact-cone (MEASURED; other Exp 3B–3E not started)

69 mixed rows per geometry (canaries + long27 + 30 Libri90), `--with-offline` same-running-mel:
| Geometry | stream WER | same-mel whole | stream−whole (DERIVED) | whole-token exact | hidden cos known clips | enc RTF |
|---|---|---|---|---|---|---|
| U24 streaming | 8.5674% | 2.2940% | +6.2734 pp | — | — | 0.1499 |
| Q16/A96 | 2.4813% | 2.3408% | +0.1404 pp | 0.536 | 0.9267 | 0.2453 |
| **Q32/A96** | **2.2940%** | 2.3408% | **−0.0468 pp** | 0.652 | 0.9465 | **0.1734** |
| Q24/A48 (partial) | 2.4813% | 2.3408% | +0.1404 pp | 0.420 | 0.9357 | 0.1360 |

- **Q32/A96 is the best streaming point measured**: matches/beats same-mel whole-file, 1 collapse,
  0 known-clip collapses, only ~16% enc-RTF over U24.
- **Exact-cone U5 gate FAILS everywhere** (known-clip final-hidden cosine 0.9267–0.9465 < 0.96;
  whole-token exact 0.42–0.65, not 1.0). A96 = close to offline, **not** exact offline.
- Caveat: the whole-file reference uses geometry-aligned running-normalizer mels (u24 whole
  2.2940% vs others 2.3408%), so stream-vs-whole deltas partly reflect normalizer schedule.
Files: `results/exp3a_cone_*.json`, `docs/wave15_sprint/exp3a_*.md`.

---

## 6. Paced wall-clock token latency (MEASURED, rate=1.0, 22 utts each)

| Metric | U24 | U24H14 |
|---|---|---|
| **TTFT p50** | 3.391 s | **2.703 s (−0.688 s)** |
| TTFT p95 | 3.620 s | 2.870 s |
| token lag p50 | 2.585 s | 2.496 s |
| token lag p95 | 3.284 s | 3.278 s |
| inter-chunk gap p50 | 1.266 s | 1.281 s |
| EOS finalize p50 | 0.360 s | 0.328 s |
| compute RTF | 0.1763 (5.7×) | 0.1589 (6.3×) |
| chunk ms mean | 200.4 | 180.3 |

**User-facing conclusion:** first words at ~2.7–3.4 s; steady words ~2.5 s behind speech in bursts
every 1.28 s, in both configs. Sub-second final-quality captions are NOT achieved; only a mutable
preview (with measured accuracy/flicker costs) can show ~1 s text.
Files: `results/paced_token_latency_u24.json`, `results/paced_token_latency_u24h14.json`,
`docs/wave15_sprint/paced_results.md`.

---

## 7. Current candidates and open decisions (for the research model)

1. **U24H14** — better accuracy (Libri90 −0.17 pp, 0 collapses), faster TTFT (−0.69 s), faster
   compute (−10%). Needs: full-Libri gate (5,559 utts; effective ≤ 2.73429% rescue baseline,
   0 regressions), Earnings22 check, then promotion as default/profile. **Run is paused for user
   disk cleanup/permission.**
2. **Q32/A96** — best WER vs same-mel whole (−0.047 pp) at +16% enc RTF; U5 hidden gate failed, so
   promote (if at all) as an *accuracy operating point*, never as "exact offline". Needs the same
   full-Libri gate and normalizer-schedule disentangling.
3. **MT-KV** — correctness proven (bit-exact spine). To become useful it needs: probe re-encode
   elimination beyond RelPos (spine-KV reuse/probe scheduling), then paced TTFT/mutable-lag
   measurement, then Exp 1C tuning. Currently ~2.3× U24 cost; do not ship.
4. **Live-caption UX** — committed-only display is ~2.5 s behind speech. The honest options are
   mutable preview (h≥8–16 with Exp 1C anti-flicker) vs accepting lag. h=6 preview is disproven.
5. **Dead ends to not retry:** tail pads (2A), tiny-Q zero-pad (2E), virtual Mean-KV (2C structural),
   reflect/damped/per-layer pads without new graph transforms, T=6/7 single-max slicing.
6. **Data ready for Phase 3D:** 32,995-chunk feature dump (blank prob, token logprob, frame norms,
   raw-mel dB) for collapse-detector work (H01/H04v2/Z1/H02/H06), plus pause-DEVL (3B), H16 (3C),
   H13 router (3E), memory/startup (4A), pre_encode DQL cache (4B), UI (4D) — all unstarted.

## 8. Reproducibility map

- Engine: `frost/stream/stateful_encoder.py` (U24H14 preset, RelPos single-max hook, feature-dump
  join stats), `frost/stream/feature_dump.py`, `frost/stream/relpos_slice_cache.py`,
  `frost/stream/local_agreement.py`.
- Harnesses: `experiments/{offline_libri_bench,full_libri_bench,earnings22_aa_bench,
  paired_digit_timing,exp1a_lookahead,mtkv_proto,exp1d_parity,exp2a_tailpad,exp2b_pad_zoo,
  exp2c_future_mass,exp2e_negative_control,exp3a_exact_cone,paced_token_latency}.py`.
- Results: `results/*.json` cited per section above (all committed); per-utterance checkpoints and
  the 13 MB feature dump live under `%LOCALAPPDATA%\Temp\opencode\wave15\` (temp, not archival).
- Reports: `docs/wave15_sprint/` (task01_views, task01c, task02, task03, task04, task05,
  phase1_scaffold, exp1a_results, mtkv_results, mtkv_single_max_results, exp1d_*,
  exp2ab/exp2ce harnesses, exp2a/exp2b/exp2e results, h14_results, h14_integration,
  exp3a_harness, exp3a_q16a96_results, exp3a_q32_q24_results, paced_harness, paced_results).
- Master compendium: `docs/FROST_ASR_COMPLETE_RESEARCH_COMPENDIUM.md` (Wave-15 addendum B.1–B.7).
- Git history: `a47ad26` → `93bb891` → … → `3ff530b` (all pushed to `Keshav-63/frost-asr` main).
