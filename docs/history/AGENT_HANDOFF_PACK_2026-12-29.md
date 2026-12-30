# Frost Q8/A6 Dual-State Streaming — Agent Handoff Pack

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Target worktree:** `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\worktrees\frost-dual-state-streaming` (commit `f575841`)  
**Model dir:** `C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2`  
**Split manifest:** `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave17\wave17_splits.json` (`split_digest: dae83b8cdabcf751`, `dev_screen` keys SHA-256: `75948128f2c6c49507d9f7f481e41bea34983e6a24c0ff6b4fba1e514fe05183`)  
**Step-3 checkpoint (holds `u24_control` rows):** `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave17\step3_ckpt\baseline\rows.jsonl`  
**Disk free on `C:` (checked 2026-12-29):** `2.837 GiB` (memory-only graphs required; omit `--cache-dir`).

---

## 1. Complete Verified Resource List (What to Attach / Feed)

### A. Start Here — Core Markdown Docs
1. [frost_q8a6_deep_research_report.md](file:///C:/Users/Keshav%20suthar/.gemini/antigravity-cli/brain/a6dd2dff-2035-4d02-97ba-0d1e6201c60a/frost_q8a6_deep_research_report.md) — **Primary zero-ORT synthesis** (claim verification, 30-row atlas, `P1` kill, `P2` audit, 2022–2026 lit check, ranked matrix, `P3A/B/Z/C` plan, §8 pre-reg schema).
2. [atlas_and_p1.txt](file:///C:/Users/Keshav%20suthar/.gemini/antigravity-cli/brain/a6dd2dff-2035-4d02-97ba-0d1e6201c60a/scratch/atlas_and_p1.txt) — Raw zero-ORT recomputation trace (all 26 `Q8/A6` edits + `P1` horizon splices).
3. [FROST_FRONTIER_MODEL_ACCURACY_RESEARCH_PACKET.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/FROST_FRONTIER_MODEL_ACCURACY_RESEARCH_PACKET.md) — Original research packet & §12 JSON schema.
4. [VALIDATION_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/frost_dual_state_preview/VALIDATION_REPORT.md) — Validated `Q8/A6` dual-state preview gates & horizon table.
5. [LIVE_SERVER.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/frost_dual_state_preview/LIVE_SERVER.md) — Localhost server API & silence smoke contract.
6. [EVALUATION_CONTRACT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave17_research/EVALUATION_CONTRACT.md) — Official OASR scoring, pacing, and locked-eval rules.
7. [PRODUCT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/PRODUCT.md) — Product contract & scope boundaries.

### B. Prior Experiment Markdowns (Context & Closed Negatives)
- [WAVE15_STATUS_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/WAVE15_STATUS_REPORT.md) — Offline INT8 anchor (`0.0634 RTF`, `2.0795%` OASR), `H14`, `Exp 3A` (`Q32/A96`), `feature_dump` (`32,995` rows), paced `U24`/`U24H14`.
- [WAVE14_RESCUE_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE14_RESCUE_REPORT.md) — `Z1` rewind + mean-halo quarantine (`31/31` Libri rescues, `0` false triggers).
- [WAVE12_RESEARCH_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE12_RESEARCH_REPORT.md) — `IAR` / 1024-dim mean-offset (`long27` `6.52%→2.35%`; prototype lived in temp `wave12/iar_proto.py`, not in `experiments/`), `pre_encode` cache (`−8.6%` RTF, needs DQL fix), `cum_prior` leading-silence normalizer.
- [WAVE11_COLLAPSE_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE11_COLLAPSE_REPORT.md) — Root cause: conv-edge tail-4 attention lock-on (L19–20) → predictor-state blank fixed point.
- [WAVE11_ATTN_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE11_ATTN_REPORT.md) — Attention locality stats (diffuse global; `162/192` heads `R98>=25`; no attention sink).
- [WAVE10_SELECTIVE_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE10_SELECTIVE_REPORT.md) — Chunk router negative (`AUC 0.61`, collapsed `354`) vs strong **utterance-level** `n_ambig`/`sum_tok_loglik` (`AUC 0.789/0.814`).
- [WAVE10_HALO_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE10_HALO_REPORT.md) — `mean` halo vs `mean_tailgate` & `mask_tail4_L18_23` (`0/47` collapses).
- [WAVE13_WORK_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE13_WORK_REPORT.md) — `final_pass="digit"` (`E22` `7.645%→7.184%`), `H15` beam kill, `BO-CMVN` fail, `H01` kill, `H02` per-head quarantine **never run**.
- [LIBRI_FULL_BENCH_SMART_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/LIBRI_FULL_BENCH_SMART_REPORT.md) — Full-Libri `final_pass="smart"` (`−0.195 pp` Whisper-proxy; paired refine cost).
- [TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/TRAINING_FREE_STREAMING_RESEARCH_SYNTHESIS.md) & [WAVE17_FRONTIER_PLAN_COMPARISON.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/research/WAVE17_FRONTIER_PLAN_COMPARISON.md).
- Closed-experiment docs (do not re-run): [exp2a_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2a_results.md), [exp2b_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2b_results.md), [exp2ce_harnesses.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2ce_harnesses.md), [exp2e_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2e_results.md), [exp12_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/exp12_results.md), [exp13_pc_softmax_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/exp13_pc_softmax_results.md), [m5_benchmark.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/m5_benchmark.md), [WAVE10_DQL_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE10_DQL_REPORT.md), [WAVE10_FFNDIET_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE10_FFNDIET_REPORT.md).

*(Confirmed absent from worktree — do NOT cite as locally opened: all 7 `docs/wave13_research/*` files and `docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md`.)*

### C. Primary Results JSONs
- [frost_q8a6_dual_state_preview.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_q8a6_dual_state_preview.json) (`Q8/A6` 30 rows, `preview_events`, `trace`, `offline_teacher`)
- [wave17_step3_q8a6_paced.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_q8a6_paced.json) (paced `Q8/A6`, `ort_version 1.22.0`, `RTF 0.141553`)
- [wave17_step3_small_e_baseline.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_small_e_baseline.json) (`Q5/A3..Q8/A6` + `u24_control` summary; unpaced RTF caveat)
- [wave17_step4_jmt_fir_probe.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step4_jmt_fir_probe.json) (`JMT-FIR` `KILL`)
- [wave17_step5_rts.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step5_rts.json) (`RTS` graph controls + timing gate)
- [wave17_step1_exp11_replay.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step1_exp11_replay.json) (`Exp 1.1` OASR replay)
- [wave17_step2_corp_control.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step2_corp_control.json) (`CORP` `0%` control)
- [wave17_historical_oasr_rescore.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_historical_oasr_rescore.json) (sibling OASR rescore)
- [libri_full_offline_int8.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/libri_full_offline_int8.json) (`single_shot_encode` `0.0634 RTF`, `2.0795%` OASR)
- [frost_dual_state_live_server_smoke.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_dual_state_live_server_smoke.json) (silence smoke only)

### D. Source Code & Tests
- Runtime engine: [stateful_encoder.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/stateful_encoder.py), [dual_state_live.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/dual_state_live.py), [lookahead_preview.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/lookahead_preview.py), [relpos_slice_cache.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/relpos_slice_cache.py), [feature_dump.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/feature_dump.py), [local_agreement.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/local_agreement.py)
- Live frontend & server (`P2` targets): [dual_state_live.js](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/dual_state_live.js), [frost-capture.worklet.js](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/frost-capture.worklet.js), [frost_dual_state_live_server.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/frost_dual_state_live_server.py), [stateful_live_server.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/stateful_live_server.py), [mic_client.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/scripts/mic_client.py)
- Experiment harnesses: [frost_q8a6_dual_state_preview.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/frost_q8a6_dual_state_preview.py), [wave17_eval_contract.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/wave17_eval_contract.py), [exp2c_future_mass.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/exp2c_future_mass.py), [exp1a_lookahead.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/exp1a_lookahead.py), [wave17_step3_small_e_baseline.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/wave17_step3_small_e_baseline.py), [wave17_step3_q8a6_paced.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/wave17_step3_q8a6_paced.py), [wave17_step5_rts.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/wave17_step5_rts.py)
- Pure/unit tests: [test_frost_dual_state_live.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/test_frost_dual_state_live.py), [test_frost_dual_state_preview.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/test_frost_dual_state_preview.py), [dual_state_live_error_harness.mjs](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/dual_state_live_error_harness.mjs), [test_exp2c_future_mass.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/test_exp2c_future_mass.py), [test_wave17_eval_contract.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/test_wave17_eval_contract.py), [test_wave17_step3_small_e_baseline.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/test_wave17_step3_small_e_baseline.py), [test_wave17_step5_rts.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/tests/test_wave17_step5_rts.py)

---

## 2. Prompt for Deep Research Agent (Adversarial Second Pass)

```text
Act as an adversarial senior ML research scientist in streaming ASR, transducers (TDT/RNN-T), and CPU-only inference.
Read these attached files first:
1. frost_q8a6_deep_research_report.md (our zero-ORT audit + atlas + DEVL/Tier-A/B plan)
2. atlas_and_p1.txt (raw zero-ORT recomputation)
3. FROST_FRONTIER_MODEL_ACCURACY_RESEARCH_PACKET.md (original packet & §12 schema)
4. Worktree docs/results listed in frost_agent_handoff_pack.md §1 (do NOT cite docs/wave13_research/* or WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md as opened — they are absent).

Context (strictly single-model, training-free, CPU-only):
- Frozen parakeet-tdt-0.6b-v2 INT8 (encoder+decoder+joiner), onnxruntime==1.22.0, 2 threads, Intel i3-1115G4 (AVX-512 VNNI), 8 GB RAM, 2.84 GiB free on C: (memory-only graphs).
- Current Q8/A6 dual-state (8 core + 6 lookahead = E14 = 1.12 s, mean conv-halo, running_aligned_Q8_A6): 0.313 s p50 / 0.489 s p95 model-clock token preview lag (first_preview wall 1.188 s p50), 0.1336–0.1416 RTF, 4.0625% OASR (26/640 on dev_screen) vs U24 1.5625% (10/640) and offline single_shot_encode 1.875% (12/640; full-Libri 2.0795% OASR at 0.0634 RTF!).
- Zero-ORT atlas found 12/16 (75%) of the Q8/A6->U24 gap is two mechanisms: test-clean:1460 true Z1 blank-run collapse (+6 edits, ch14..19) and ch00 onset errors (+6 edits across test-other:550/534/1342, where RunningNormalizer has only 48/112 mel frames vs 320 in U24). test-other:534's Z1 flag is an accidental core=1 (20 ms) trailing-tail confirmation.
- P1 preview-to-stable text reuse is KILLED (2/26 oracle edits).

Your job (challenge our conclusions; find genuinely NEW training-free mechanisms we missed):
1. Stress-test our DEVL (arXiv:2611.20064) single-model CPU hypothesis: Q8/A6 (0.134 RTF) + single_shot_encode EOS verify (0.0634 RTF) ≈ 0.197 RTF even at 100%. What hidden CPU/RAM/ORT-arena/latency costs or dynamic-shape pitfalls break this on a 2-core i3 with 8 GB RAM for 20–30 s utterances or live multi-clause sessions?
2. Attack the ch00 onset problem mathematically: besides Q8-H14 (chunk-0 A16) and cum_prior, is there a zero-extra-pass, training-free way to stabilize chunk-0 RunningNormalizer & predictor/encoder cold-start (e.g., dual-pass chunk-0 warmup after 2 chunks? cross-turn normalizer carry-over? reflection/energy-weighted early Welford? silence-trimmed block alignment)? Give exact equations and falsifiable predictions.
3. Re-examine Wave-12 IAR / 1024-dim mean-offset (x + (my - mx)) and why it differs fundamentally from killed JMT-FIR (fir_r32). Should we also test a predictor-state / blank-fixed-point escape rule (since Wave-11 proved the collapse frames are decodable once predictor state z escapes)? Derive a concrete, reference-free online escape trigger + test plan (NO oracle inputs!).
4. Check if ANY genuinely new 2025–2026 training-free technique exists for:
   (a) FastConformer CPU speedup to recover the missing 8.8 ms on RTS Q6/E9 (T p50 78.9 ms, lag lb 0.5688 s vs 0.56 s) — e.g. accuracy-gated frame merging (arXiv:2611.36848), top-layer-only refresh, or pre_encode DQL-fixed caching;
   (b) Independent acoustic forced alignment on this CPU laptop (zero extra runtime model — offline eval only!) to unlock preview_wer and gate-eligible acoustic lag;
   (c) Causal, reference-free span/utterance triggers for P3C (beyond Z1, n_ambig, sum_tok_loglik, digit) and pause-anchored P4 without adding a second ASR/EOU model.
5. Check speaker-cluster statistics and sample-size requirements before any locked evaluation (Libri90, long47, TV, canaries).
6. Do NOT repeat closed negatives unchanged (P1, PC-Softmax, tail pads/ZeroPrompt, JMT-FIR, min-phase DWConv, static DQL, TDT beam, chunk-splice A20->A24, direct weight merging).
7. Output a concise, brutally skeptical delta report: (a) flaws/blind spots in our report, (b) at most 3 NEW mathematically concrete falsifiable ideas with exact equations & kill criteria, (c) revised priority order for the executor agent, and (d) explicit labels MEASURED / RECOMPUTED / DERIVED / HYPOTHESIS / PROPOSED. Start read-only and zero-ORT.
```

---

## 3. Prompt for Coding / Executor Agent

```text
You are the executor agent implementing and validating the staged, training-free Frost Q8/A6 recovery plan.
Read frost_q8a6_deep_research_report.md and frost_agent_handoff_pack.md §1 before touching code.

Environment & hard guardrails:
- Worktree: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\worktrees\frost-dual-state-streaming (HEAD f575841).
- Model dir: C:\Users\Keshav suthar\Desktop\frost-asr\models-native\parakeet06b-v2.
- Split file: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave17\wave17_splits.json (split_digest dae83b8cdabcf751; dev_screen keys SHA-256 75948128f2c6c49507d9f7f481e41bea34983e6a24c0ff6b4fba1e514fe05183).
- Single frozen ~0.6B model (parakeet-tdt-0.6b-v2 INT8), onnxruntime==1.22.0, threads=2, HeavyLock, ONE encoder session at a time, memory-only graphs (DO NOT pass --cache-dir; C: has ~2.84 GiB free).
- NO training, NO second ASR/runtime teacher, NO extra encoder pass on preview path.
- DO NOT run locked evaluations (Libri90, long27, long47, TV, canaries, u24_paced22) until dev_screen gates PASS and the user explicitly authorizes locked eval.
- Primary metric: official OASR via experiments/wave17_eval_contract.py (EnglishTextNormalizer + kaldialign merge_compounds=True). Report raw_hf_wer, whisper_proxy, frost.wer/CER separately. Never call preview survival (83.67%) preview WER (null). Keep alignment_clock="model_clock", gate_eligible=false until forced alignment exists.
- Keep preview_updated, words_committed, segment_finalized, and new final_refined/final_replace strictly separate.
- DO NOT retry killed directions: P1 preview-to-stable text reuse, PC-Softmax, tail pads/ZeroPrompt, JMT-FIR, min-phase DWConv, static DQL, TDT beam, chunk-splice A20->A24.

Stage 1 — P2 Live Ingestion Fixes + Deterministic Signal Tests (ZERO ORT):
1. web_ui/dual_state_live.js:405 — preserve {echoCancellation: false, noiseSuppression: false, autoGainControl: false} in the AudioWorklet catch fallback; log/surface DSP mode and fallback reason.
2. web_ui/dual_state_live.js:446 and web_ui/frost-capture.worklet.js:75 — replace silent channel-0 drop with RMS/correlation-aware stereo downmix ((L+R)/2 iff corr > -0.2, else max-RMS channel + warning).
3. experiments/frost_dual_state_live_server.py:92 & experiments/stateful_live_server.py:228-242 — replace stateless per-POST resample_poly (and silent np.interp fallback) with a stateful per-session streaming resampler (overlap-save polyphase FIR or soxr.ResampleStream); fail/warn visibly instead of silent linear interpolation.
4. scripts/mic_client.py:46-61 & 321-324 — fix unconditional np.interp and ch-0 drop in --wav mode; warn loudly if scipy missing.
5. web_ui/dual_state_live.js:411-419 & 456-471 — track max peak over entire ScriptProcessor carry buffer; flush remaining samples[position:] in fileSource.onended before stopSession(false).
6. Add tests verifying: 48k/44.1k->16k sine sweep (>60 dB alias suppression), continuous sine chunk-boundary spike-free continuity, L-only/R-only/anti-phase stereo preservation (<=0.1 dB), and 100% sample-count tail flush. Run existing suites:
   python -m pytest tests/test_frost_dual_state_live.py tests/test_frost_dual_state_preview.py tests/test_wave17_eval_contract.py -q
   node --check web_ui/dual_state_live.js

Stage 2 — Tier-B DEVL Controls + P3Z on dev_screen ONLY (30 clips, AB/BA reps=2):
(Pause for explicit user go-ahead if required before heavy ORT inference.)
Run sequentially under HeavyLock, saving checkpointed JSON matching report §8 schema (including per_clip, encoder_s/stable_decode_s/preview_decode_s/refinement_s, peak_rss_mb, backlog, contention_flag, ort_version="1.22.0", threads=2, weight/graph hashes):
1. CTRL_Q8A6_BASE — reproduce 26 edits (4.0625% OASR) + 30/30 preview identity.
2. P3A_ALL_U24_EOS (CONTROL_ONLY) — must reproduce saved u24_control (step3_ckpt/baseline/rows.jsonl, config=="u24_control") 10 edits (8S/1D/1I) 30/30 EXACT before any selective arm runs.
3. P3B_ALL_OFFLINE_RUNNING_EOS (CONTROL_ONLY) — single_shot_encode + batch_tdt on already-computed running_aligned_Q8_A6 mel (isolates A6 context vs ch00 normalizer on test-other:550/534/1342).
4. P3B_ALL_OFFLINE_UTT_EOS (CONTROL_ONLY) — single_shot_encode + batch_tdt on utterance-norm mel (must reproduce offline_teacher 12 edits 30/30 EXACT; measure peak RSS & EOS latency of single_shot_encode inside the same live-style runtime!).
5. P3Z_STOCK_OFFLINE_UTT — stock CollapseDetector(tail_cancel=True) trigger -> single_shot_encode EOS refine (2 flagged rows: test-clean:1460 & test-other:534; ALL 28 non-flagged rows MUST remain bit-exact).
6. P3Z_MINCORE4_OFFLINE_UTT — ignore Z1 confirmation when trailing chunk core < 4 (fixes test-other:534 20 ms core=1 tail trigger; 29 non-flagged rows MUST remain bit-exact).
7. Optional only if single_shot_encode peak RSS / latency passes: wire non-mutating final_refined/final_replace event + read-only Z1 (core>=4) into frost/stream/dual_state_live.py and verify preview_updated is untouched.

Stage 3 — Targeted Tier-A Q8/A6 Onset & Drift Probes (dev_screen ONLY; fit parameters ONLY on disjoint calib_train/calib_dev, NEVER dev_screen!):
1. Q8-H14: chunk-0 A16 + mean halo -> steady Q8/A6 + mean halo (targets test-other:550/534/1342 ch00 gap). Measure chunk-0 TTFT impact vs steady lag invariance.
2. Q8/A6 mean_tailgate + W96 (already implemented flags in stateful_encoder.py).
3. Q8/A6 1024-dim per-channel mean-offset x + (my - mx) and Identity-Anchored Ridge (IAR: x@W + b) — re-implement cleanly from WAVE12_RESEARCH_REPORT.md §1.2 (wave12/iar_proto.py is not in experiments/); fit ONLY on disjoint calib_train, tune lambda ONLY on calib_dev, eval frozen on dev_screen.
4. Exp 2C tail-4 logit penalty (L18–23) and late-layer temperature (L19–20) using existing experiments/exp2c_future_mass.py (tune scalar ONLY on calib_dev, eval frozen on dev_screen).
5. Optional diagnostic: Q8/A8 (E=16) and Q10/A6 (E=16) to unconfound Q8/A6 (mean) vs U24 (none) geometry gap.

Stage 4 — P3C Broader Causal Selective Trigger (ONLY after P3Z passes):
- Fit/freeze <=4 causal, reference-free features on disjoint calib_dev / Wave-15 feature_dump (Z1 core>=4, ch00 join entropy/p_blank ambiguity, utterance n_ambig / length-normalized sum_tok_loglik, hypothesis digit flag).
- Evaluate frozen on dev_screen with an AB/BA random-matched same-audio-fraction control.

Reporting & Stop Rules:
- Every arm must emit the §8 JSON schema with paired clip-cluster bootstrap CIs (10,000 resamples; fetch speaker IDs for speaker-cluster CIs when available), Holm-Bonferroni correction across non-control arms, per-clip regret, 0 new empties/loops/collapses, and hard RTF gate <= 0.20 (including refinement_s).
- STOP and report honestly if a gate fails, if any non-flagged row changes in P3Z, if any preview event mutates, or if peak RSS/latency breaks the 8 GB / 0.20 RTF envelope.
- Commit cleanly on the worktree branch only after tests pass; return a concise summary table + exact artifact paths.
```
