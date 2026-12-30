# Wave-12 Research Report — Frontier Swarm, New Mechanisms, and Negative Results

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-20. Status: **in progress / working report** (all numbers from local cached eval assets;
full LibriSpeech validation intentionally deferred; nothing here changes the default `U24` yet).

## 1. Executive summary

A 27+ agent swarm (synthesis, speed/latency, accuracy, attention/KV, conv/FFN, scheduling, TDT decoder,
int8/quantization, memory/runtime, normalization, frontend, collapse/detector, Earnings22 errors,
post-processing, evaluation methodology, ranking/evidence, cascade/final-pass, moonshots, frontier theory,
hidden-state alignment, ROVER, warm-start math, plus builders) produced the following concrete outcomes.

### New validated or strongly supported mechanisms

1. **Local rewind + halo-quarantine collapse rescue** (`wave12/rewind_rescue_eval.py`)
   - On `long47` (47 clips, 692.8 s): baseline raw WER 5.410% (frost) / 5.258% (Whisper) with collapses
     `known:1455` (63.3%) and `test-clean_long:1790` (65.6%).
   - Rewind `R=2` chunks before the first zero-token alert and replay the rest of the utterance with
     mean conv-halo (`--rewind-back 2 --quarantine-chunks rest --quarantine-mode mean`):
     **raw WER 2.73% frost / 2.63% Whisper; 0/47 collapses; both rescued** (`1455` 2.04%, `1790` 0.0%).
   - **Prefix bit-exact U24 on all 47 clips** (45/47 untouched, Z1 triggered on exactly the 2 true
     collapses), 0 new collapses, **extra enc time 0.89 s total for 47 clips** (0.13% of audio).
   - Matches wave-11 counterfactual reference exactly (`zero_then_halo_c5` 1455 = 104 tok/2.04%,
     `zero_then_halo_c3` 1790 = 73 tok/0%). Replaces whole-file fallback with a local 1-pass-like repair.

2. **Identity-Anchored Ridge (IAR) test-time hidden-state calibration** (`wave12/iar_proto.py`, `iar_*.json`)
   - Closed-form 1024×1024 affine map `x @ W + b` aligned streaming U24 final-layer frames toward
     whole-file frames, fit on 24 calibration clips (no gradients, no weight updates; 4 MB fp32 matrix;
     dense matmul cost ~0.52 ms per audio second → e2e RTF +~0.0005).
   - Frame fidelity: held-out MSE −20.7%/−19.7% (speaker/halves), cos 0.889→0.917; identity-anchored ridge
     beats plain ridge/Procrustes/low-rank/affine; stable rank ≈9.8.
   - **Collapse rescue**: on `long27`, TDT decode WER 6.522% → **2.174%** (all-mode; rescues 1455 & 1790);
     on `long47` frames (utterance-norm), Whisper 5.258% → **2.419%**, frost 5.410% → **2.521%**, 0
     collapses, 5/47 clips changed (1455 −30 edits, 1790 −21, 1571 −2; 319 +1, 2285 +1).
   - **Production running-normalizer session** on the 282-utt sample: effective WER 2.450% (clean 1.722 /
     other 3.413) vs baseline 2.416% (1.781 / 3.256) → +0.034 pp (net +2 edits), fallbacks **31 → 9**,
     pure 1-pass WER **10.105% → 3.092%**; 24 clean utts unchanged.
   - **Running-normalizer fallback utts (31)**: pure streaming WER 41.967% (478 edits) → **5.707%**
     (65 edits, all-mode) / 11.15% (safe) / 13.17% (tge48); baseline whole-file fallback effective WER on
     these utts is ~2%, so IAR alone is not yet as good as fallback but is true 1-pass and rescues most.
   - **Cross-domain**: Monsoon-fit IAR (fit on 24 non-Libri clips) rescues Libri long27 collapses
     6.522% → 2.435% (domain-general mechanism); combined Libri+Monsoon fit at alpha=100 gives Libri90
     2.473%, long27 2.174%, TV 2.395%, Monsoon6 3.333% (TV/Monsoon unchanged vs baseline; Libri90 +0.058 pp
     / +1 edit).
   - **Simpler transform**: a single **per-channel mean-offset vector** `x + (my − mx)` (1024 params,
     zero matmul) already rescues long27 6.522% → **2.348%**; Libri90 2.415% → 2.473% (+1 edit);
     TV+Monsoon6 unchanged. Global scalar scale+shift behaves similarly. The dense matrix adds only small
     extra gain (25 vs 27 edits on long27).
   - **Caveat**: IAR/shift are closed-form calibrated transforms fit on paired streaming/whole-file
     calibration audio, not weight fine-tuning; output-calibration variants, boundary maps, and
     decoder/joiner precision upgrades were negative. Need broader T1/full validation + fallback interplay.

3. **Pre-encode lookahead-frame cache** (`wave12/preencode_cache_lib.py`, rejected for now)
   - Reuses the 24 overlapping pre_encode lookahead frames from the previous chunk (steady chunks feed
     136 rather than 328 mel frames; graph patch verified parity on chunk 0; DQL scale drift gives
     steady-frame max_abs ≈0.11).
   - Libri90: enc RTF 0.1206 → 0.1102 (clean, −8.6%), 0.1155 → 0.1059 (other, −8.3%); chunk mean
     140.4 → 128.2 ms; 88/90 exact U24, 1 word edit (WER 2.63/3.13 → 2.63/3.29).
   - **long47: introduces a new collapse** (`test-clean_long:319` 0% → 61.1% WER) and 28 word edits;
     enc RTF only 0.1119 → 0.1097. **Rejected** as-is; fixing DQL scale consistency would be required.

4. **Exact graph speed optimizations** (`wave12/graph_speed_lib.py`, `graph_speed_relpos_rerun.json`)
   - All transforms pass raw 74/74 parity over 7 geometries, IOBinding parity, and 16 s streaming parity.
   - **rel-pos column trimming** (slice `linear_pos_k` to `T_total+E-1`, e.g. 207 vs 335 at steady):
     bit-exact; paired test base raw median 131.56 ms vs relpos 127.27 ms (−3.26%); stream median
     133.61 → 131.41 ms (−1.67%). Low-risk exact speed win (~1.7–3.3%).
   - QKV MatMulIntegerToFloat fusion: bit-exact, neutral speed. `conv_nomask` and `dw_zp_fold`: bit-exact
     but slower in ORT (−5–8% chunk) in this test → do not adopt.

5. **Normalizer**
   - **Aligned Welford schedule for lookahead presets**: current blocks 128/192/256/320/+128 delay U20H
     (first window 288 mel) by +0.32 s and U22H (304 mel) by +0.16 s. New schedules `128,192,256,288,+128`
     (U20) / `128,192,256,304,+128` (U22) give **identical WER/tokens** on 24 clean utts and remove the
     first-chunk delay (first token wall 3.130 s → 2.850 s for U20H; first-chunk emit-ready 0.283 s →
     0.003 s).
   - **Leading-silence weakness**: prepending 3 s / 6 s silence to 24 clean Libri utterances raises
     baseline running-normalizer mean WER **1.96% → 3.10% / 4.05%** (one fallback on sil3). Cause: early
     Welford blocks accumulate silence. 12-utt variant screen (clean / sil3 / sil6 mean WER):
     baseline 0.27 / 0.27 / 2.49%; `skip_lead_p4` 0.27 / 1.31 / 1.66%; `weight_hard` 0.27 / 0.27 / 1.31%;
     `shrink_nb256` 0.27 / 0.81 / 2.68%; **`cum_prior` 0.27 / 0.27 / 0.62%** (clean unchanged, sil6 best).
     Needs validation on broader clean/other sets; promising robustness fix.

### Speed/latency/scheduling findings
- **Q24/A24 (E=48)**: enc RTF 0.0996 vs 0.1135 baseline (~12% faster), other WER tied 3.130%,
  clean WER 2.805% vs 2.630% (+0.175 pp) → throughput lead, not accuracy-neutral.
- **Q20/A20 (E=40)**: worse (2.717/3.460; overall 2.975 vs 2.80). **Q24/A20H**: worse (2.805/3.624;
  3.089). Fixed-window cadence gains are real but currently trade accuracy.
- **W96**: 90/90 exact, 0 word edits, 1 token difference; paired timing noisy under swarm load
  (needs clean interleaved rerun); memory: KV −25%, LinPosCache −22%, expected ~1.7 GB with memory stack.
- **Warm-start overlap solver**: mathematically, exact unchanged full-layer outputs = 0/24 at every layer
  (attention mixes new keys everywhere); no cheap exact reuse. Dual-Q Q16→Q32 ~30–34% steady encoder
  time cut is the realistic aggressive route (untested accuracy/collapse risk).
- **500 ms streaming**: all agents converge — strict committed 500 ms with zero accuracy drop is not
  achievable with this frozen encoder; best frontier ~1.6–1.9 s lookahead near-parity; 500 ms is
  display-only provisional (Q4/A4–A6 or EOU-120M) with U24 commit, or a trained simulator branch.

### Accuracy/decoding/quantization findings
- **Decoder/joiner precision upgrade**: fp32-dequant of existing int8 weights changes 0/90 Libri90
  hypotheses; per-column requant variants same WER 2.61/2.62 on 20-utt screen; fp32 slower; only original
  fp32 decoder/joiner weights could unlock ~0–0.2 pp, and they are not in the repo. Closed.
- **TDT beam B=4** with naive independent vocab/duration log-softmax scoring fails: raw score favors empty
  outputs; length-normalized (`alpha=1`) hallucinates phrase insertions ("'Cause I'm not sure...",
  "I'm not going to let you get away..."), WER 2.42% → 4.89–6.38%. Needs joint TDT scoring; shelved.
- **Multi-view ROVER**: tiny/no gains on Libri90/Earnings22 (Earnings22 triple 8.113% vs U24 8.061%);
  per-chunk fallback→U20H selector gains 6 edits (8.026%) → not worth extra compute.
- **FFN dead-neuron pruning**: verified persistent dead units only 3.4–4.0% (not 15–29% sampling
  artifacts) → ~1% chunk (~2–3 ms), moderate risk; not priority.
- **Quantization/mixed precision**: residual/activation quant ceiling proven (resid:all identical
  hypotheses); block-Hadamard / outlier bypass / SmoothQuant not worth it.
- **Earnings22 errors**: 44% function words, 17% rare entities (arqit/arcit 19, rmb 16, ebitda 12,
  quantumcloud 11...), 34% content morphology, 5% numbers. Causal reuse oracle 41 entity edits (0.27 pp);
  naive text hotword memory overcorrects massively (needs strict rare/OOV gating); generic finance
  lexicon/TDT logit bias possible (~0.15–0.3 pp).
- **Two-clock provisional**: M8/U8 existing display gives visual lag 1.73/2.35 s; Q16 cadence floors p50
  ~1.2 s. True 500 ms display requires Q4/A4–A6 provisional or EOU-120M (~0.16–0.29 s lag) with U24
  authoritative commits.

### Statistics/evaluation
- Full LibriSpeech effective clean/other chapter-cluster SE ≈ ±0.27/±0.52 pp; 0.1 pp full-set changes
  need ~2,850–6,400 utts depending on effect heterogeneity; T0 (Libri90+long47) only screens ≥~1 pp.
- Created disjoint T1-A/T1-B fixed-hash 500-utt subsets (250 clean + 250 other, all 31 fallback utts
  force-included, 2× error oversampling, reweighting metadata) at `wave12/t1_subsets.json`.
- Timing: use interleaved repeats ≥5, n≥200; under concurrent agent load measurements drift >20–50%,
  so all timing claims need quiet paired reruns.

## 2. Artifacts (temp `%LOCALAPPDATA%\Temp\opencode\wave12\`)
- Builders/prototypes: `rewind_rescue_eval.py`, `iar_proto.py`, `preencode_cache_lib.py`,
  `test_preencode_cache.py`, `graph_speed_lib.py`, `test_graph_speed.py`, `normalizer_variants.py`,
  `test_normalizers.py`, `precision_lib.py`, `eval_precision.py`, `tdt_beam_eval.py`.
- Results: `rewind_rw_long47_r2rest.json`, `iar_long47.json`, `iar_tdt_eval.json`, `iar_session_all.json`,
  `preencode_cache_results.json`, `preencode_long47.json`, `graph_speed_relpos_rerun.json`,
  `norm_U20H.json`, `norm_silence_screen.json`, `precision_eval.json`, `beam_b4_*.json`.
- Fit maps: `iar_libri_fit_a30.npz`, `iar_running_fit_a30.npz`, `iar_monsoonfit_a30.npz`,
  `iar_combo_fit_a100.npz`, `shift_combo_fit.npy`.

## 2b. Production running-normalizer reality check (late wave-12 results)

All wave9–11 mel screens used utterance-normalized mels; the following production running-normalizer
tests changed several conclusions:

- **Rewind + halo rescue is NOT yet production-safe.** On 282-utt running-normalizer mels
  (`rewind_rw_sample282.json`), Z1 triggered 31 utterances; rewind `R=2/rest/mean` produced raw WER
  3.35% (all 282: Whisper 2.94% vs baseline effective 2.416%) with 2 new collapses (`test-clean:1630`
  1→27 edits, `test-other:2702`), and replay variants on the 31 triggered keys gave 4.74–8.96% WER vs
  baseline effective 2.019% (23 edits). Long47 u-norm results remain valid for that harness
  (5.41→2.73% frost, 0 collapses, bit-exact 45/47), but need an onset/severity trigger and fallback
  backup before integration.
- **Q32/A24 (E=56) is not accuracy-safe under running norm.** U-norm Libri90 improved (2.454/2.965%,
  enc RTF 0.0734) and u-norm long47 improved (2.37%, 0 collapses), but running-norm 282 sample gave
  effective WER **2.974%** (clean 2.464 / other 3.648) vs baseline 2.416% (1.781/3.256), +0.56 pp,
  fallbacks 11, e2e RTF 0.1045 (fast). Largest regressions: clean:303 0→20 edits, other:203 0→6,
  clean:167 2→6. So the E=56 gain is normalizer/regime-dependent.
- **Normalizer variants**:
  - `weight_hard` (speech-weighted Welford, raw-mel gate): clean 90 utts pooled WER **2.41→2.11%**
    (mean 2.95→2.41%), sil6 2.49→1.31% (12 utts), but test-other 90 utts pooled **3.58→4.17%**
    (mean 4.28→5.35%, +0.59 pp pooled / +1.07 pp mean) → **rejected as default** (only opt-in for
    clean/heavy-silence scenarios).
  - `cum_prior`: clean 90 pooled 2.41→2.77% (+0.47 pp mean) → rejected default.
  - `skip_lead_p4`: clean90 identical to baseline; helps sil6 (12-utt screen −0.83 pp) but sil3 mixed.
  - Aligned U20/U22 Welford schedules: identical WER/tokens, removes +0.32 s / +0.16 s first-window
    delay (kept as low-risk fix if presets are used).
- Running-normalizer fallback-31 IAR test: pure streaming WER 41.97% → 5.71% all-mode / 11.15% safe /
  13.17% tge48; baseline whole-file fallback effective is 2.02% (23 edits). IAR regularizes collapse but
  should be paired with fallback or used as an optional calibration mode.

## 2c. Final-pass / router accuracy gains (training-free, same frozen model)

- **Earnings22 (exact parent-level Whisper)**: streaming effective 8.061% → **always-refine 7.579%**
  (−0.482 pp; pooled 7.573%). Because 64 fallback chunks already refine, extra passes only for non-fallback:
  - refine non-fallback chunks containing digits (`has_digit`, 97 chunks): total passes **47.2%** of
    chunks → WER **7.525%** (−0.535 pp, better than always; all 6 parents improve),
  - `has_digit OR top-50% token-rate` (174 chunks, 69.8% total passes) → **7.440%** (−0.621 pp),
  - duration ≥20 s (48.7% passes) → 7.610%; duration ≥15 s (73% passes) → 7.579%,
  - top-30% token-rate alone (83 passes) → 7.717%.
  - Cost: offline RTF 0.069; e2e 0.156 → ~0.178 (digit), ~0.192 (digit|fast), ~0.210 (always).
- **LibriSpeech**: full gz lacks whole-file hyps except fallback; from Libri90/Libri180 stored results:
  Libri90 2.803→2.460% (−0.343 pp; 7 help/2 hurt), Libri180 2.728→2.639% (−0.089 pp; 14/11 help/hurt,
  oracle 2.135%). Full-set duration sweep (fraction of utts/audio/edits captured): ≥6 s 44.9/70.1/63.5%,
  ≥8 s 29.6/54.8/48.4%, ≥10 s 19.8/42.4/34.5%. Estimated full always-refine gain −0.10 to −0.34 pp
  (2.73→~2.39–2.64%, unmeasured).
- **Frost-native router**: collapse alert → whole-file fallback; else refine when digit OR duration/score
  gate (`ln dur + 1.2·digit + 0.6·comma` top ~45% utts/69% audio), or simple duration ≥6 s (50% utts /
  74% audio, Libri90 2.460%). Native duration AUC 0.66–0.82; p110 AUC 0.898/29% refine remains stronger
  but external. Recommend adding a `final_pass` smart router option (stop-time compute only; streaming
  commit unchanged).

## 2d. Causal collapse trigger analysis (for production-safe rewind)

- Only 31/282 sample282 utts have an interior zero-token chunk; long47 has 2/47; Libri90/TV/Monsoon/halo-long47
  traces (144 utts) have **zero interior zeros → zero-based rules have 0 FP on 393 negatives**.
- Of the 31: 16 strict runaways (never emit again), 10 recover partially after a zero pair, 5 single-zero.
- Recommended causal trigger: **fast** at first zero chunk `t`, fire if chunk token count at `t-1` or `t-2`
  is ≤0.33× or ≥2.0× the prior median (`k≥2`), rewind to earliest anomaly−1; **slow** otherwise fire at
  the 3rd consecutive speech-active zero (≥3.84 s), require ≥3 prior tokens and ≥1 chunk remaining.
  Estimated triggers: 21–23/282 sample + 2/47 long47; precision ~100%, recall 81–85% (mild single-zero
  cases handled by whole-file fallback). Zero FPs on 393 other traces.
- Verified: fast-onset replay on 7 sample utts (`294,1455,1467,1531,1790,1959,2702`) gives raw Whisper
  WER equal to whole-file fallback (1.22% on those 7; `2702` needs rewind-to-onset−1). `1630` still fails
  halo replay (needs deep rewind t0=0 plus predictor/KV reset or fallback backup); `2702` was fixed by R3.
- With replay + fallback backup when trailing zeros/token rate still abnormal, expected effective WER
  ≈2.42–2.43% vs baseline 2.416% with zero new collapses and much lower pure-streaming WER.

## 2e. Causal post-processing / ITN on Earnings22 (no ORT)

- Baselines (pooled Whisper): Earnings22 WER 8.0605%, CER 4.0097%; Libri clean 1.8660%, other 3.5957%.
- **Rare-word canonicalization negative**: every strict/loose configured raised edits (+1 to +15); strict
  (canonical seen ≥2 earlier) 3 edits, 0 fixes, 3 new errors → reject. Only 1/738 substitution errors
  strictly qualifies.
- **Finance acronym ITN allowlist** (`P&L`, `P&L` from "P and L", `Q&A`, `R&D`, `M&A`, `S&P`, `D&A`, `G&A`,
  `SG&A`, `AT&T`): fires 3 times (`P and L`→`P&L` −3 edits, `Q and A`→`Q&A` −2 edits). Earnings22 WER
  **8.0605% → 8.0281%** (−0.0324 pp), CER 4.0097→3.9950, frost 13.1248→13.1064; **Libri 0 fires, bit-identical**
  under both normalizers. Worth adding as conservative ITN/display rule. A generic `[A-Z] and [A-Z]` regex
  is unsafe (hurts Libri). `QA`→`Q&A`/`MA`→`M&A` adds another −0.026 pp but ambiguous → not default.
- Boundary dedup / duplicate-word collapse / prefix-stutter all hurt or are neutral → reject.

## 2f. Integrated into repo (ready for final validation)

- **Exact rel-pos column trim** (`LinPosTrimmer`) — integrated, bit-exact parity, 158→159 tests pass.
- **Aligned Welford schedules for U20H/U22H**: `RunningNormalizer.set_encoder_geometry(core_q, lookahead)` is
  called automatically by `StatefulParakeetSession`, so U20H/U22H use `128,192,256,288,+128` /
  `128,192,256,304,+128`; U24 stays `128,192,256,320,+128`. Zero WER/token change on clean validation;
  removes +0.32 s / +0.16 s first-chunk delay.
- **`final_pass="smart"`**: new mode (`off|auto|always|smart`) — collapse/zero-output guard always
  falls back; otherwise refine when streaming text has digits OR duration ≥ 6 s (Frost-native accuracy
  router; Earnings22 ~7.53–7.59% vs 8.061%, Libri90 2.460% at ~50% utts).
- **`finance_acronym_view`** (`frost/view/itn.py`): conservative allowlist P&L/Q&A/R&D/M&A/S&P/D&A/G&A/
  SG&A/AT&T; verified Earnings22 8.0605→8.0281% (−0.032 pp), Libri 0 fires (bit-identical).

## 3. Recommended next experiments
1. Validate **rewind rescue** on 282-utt running-norm mels and (if clean) integrate as opt-in session mode;
   keeps U24 bit-exact except triggered collapses and removes whole-file fallback dependence.
2. Test **IAR/shift + rewind/halo** interplay and whether mean-bias calibration improves all Libri full/
   Earnings22 (or only collapse utts); quantify fallback interaction; decide research vs default path.
3. Validate aligned normalizer schedules + `cum_prior`/`weight_hard` on T1-A/B (clean/other/silence).
4. Re-test **W96 + relpos trim + memory stack** clean paired timing/RSS/startup; integrate zero-accuracy
   risk stack if gates pass.
5. Explore dual-Q Q16→Q32, final-pass router with Frost-native confidence, causal finance hotword bias.
6. Full LibriSpeech A/B only at the very end after these stabilise (user permission).
