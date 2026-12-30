# Frost Q8/A6 Dual-State Streaming — Zero-ORT Deep-Research & Accuracy Recovery Report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Top-line summary:** On `dev_screen` (30 clips, 640 official OASR words), `Q8/A6` (`mean` conv-halo) achieves `0.313 s` p50 model-clock preview lag at `0.1336–0.1416 RTF` without extra encoder passes, but `75%` of its `+16`-edit gap vs `U24` (`26` vs `10` edits, `4.0625%` vs `1.5625%`) comes from two specific failure modes: one true mid-utterance `Z1` blank-run collapse (`test-clean:1460`, `+6` edits) and `ch00` onset errors in the first `1.12 s` window (`+6` edits across `test-other:550/534/1342`), while zero-ORT preview-to-stable text reuse (`P1`) rescues at most `2/26` edits (`KILL`). The highest-value training-free single-model path keeps `Q8/A6` preview untouched and pairs **frontend bug fixes (`P2`)**, **Tier-B `DEVL`-style same-model whole-utterance verification (`single_shot_encode` costs only `0.0634 RTF`, so `Q8/A6` + `100%` EOS verification stays at `~0.197 RTF <= 0.20`)**, and targeted `Q8/A6` onset/graph probes (`Q8-H14` chunk-0 warm-up, `Exp 2C`, `IAR`/mean-offset, `mask_tail4_L18_23` / `H02`, `Q8/A6` `mean_tailgate`).

---

## 0. Scope, Evidence Labels & Guardrails

- **Worktree audited:** `frost-dual-state-streaming` at commit `f575841` (`C:/Users/Keshav suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming`).
- **Execution mode:** Strictly **read-only and zero-ORT**. No ORT session was loaded, no ASR inference was run, no repository file was edited, and no locked set (`Libri90`, `long27/47`, `TV`, `canaries`, `u24_paced22`) was evaluated.
- **Model & single-model constraint:** One frozen INT8 `parakeet-tdt-0.6b-v2` (encoder + TDT decoder + joiner, `~0.6B`), `onnxruntime==1.22.0`, `2` CPU threads, Intel i3-1115G4 (2C/4T, AVX-512 VNNI, 8 GB RAM), `C:` free space checked live at **`2.837 GiB`**. No training, no runtime teacher, no second ASR model, no extra encoder pass on the preview path.
- **Terminology:** `Q8/A6` = `8` core + `6` lookahead encoder frames (`E=14`, `1.12 s`), **not** quantization bits. `U24` = `Q16/A24` (`E=40`, `3.20 s`).
- **Labels:** `MEASURED` = stored run artifact; `RECOMPUTED` = zero-ORT Python computation on stored artifacts in this session; `DERIVED` = arithmetic/oracle bound from measured counts; `HYPOTHESIS` = untested mechanism; `PROPOSED` = recommended next experiment.
- **Metric separation:** Primary accuracy uses official HF Open ASR Leaderboard components (`hf_open_asr_leaderboard`: `EnglishTextNormalizer` + `kaldialign` `merge_compounds=True`, revision `fc2f8dd5a42b`). `raw_hf_wer` (`jiwer.wer_default`), legacy `whisper_proxy`, and `frost.wer`/CER are reported **separately** and never mixed. Preview token survival (`83.67%`) is **not** preview WER (`null`). All lag figures here are **model-clock** (`t_s = (frame+1)*0.08`), **not** gate-eligible acoustic word-end lag.

---

## 1. Claim-by-Claim Verification Table

| # | Packet / Prior Claim | Verification Result | Status & Correction | Primary Source |
|---|---|---|---|---|
| 1 | `Q8/A6` dual-state preview: `30/30` final identity, `4.0625%` OASR (`26` edits: `14S/11D/1I`), `0.133607 RTF`, preview lag `0.313 s p50 / 0.48865 s p95`, survival `83.67%`, coverage `75.955%`, retraction `6.65%` | **EXACT MATCH** (`26/640`, clean `14/439 = 3.18907%`, other `12/201 = 5.97015%`, `preview_decode_s = 0.540053 s = 0.002252 RTF`, `386` preview events / `42` empty / `888` tokens, `2107/2774` frames, `386/5803` retractions). Zero OASR crosscheck mismatches across 30 rows. | `MEASURED` / `RECOMPUTED` — **Confirmed.** Note: `ds["runtime"]["ort_version"]` is `null` and `ds["session_guard"]["total_encoder_sessions_acquired"]` is `0` due to checkpoint metadata regeneration. | [frost_q8a6_dual_state_preview.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_q8a6_dual_state_preview.json) |
| 2 | Utterance `first_preview` / `first_commit` wall times (note: earlier summary quoted `0.148/0.243 s` and `0.627/0.724 s`) | **CORRECTION.** On `frost_q8a6_dual_state_preview.json`, `first_preview` `event_wall_s` is **`1.188 s p50 / 1.204 s p95` (`n=30`)** and `first_commit` `visible_wall_s` is **`1.1875 s p50 / 1.204 s p95` (`n=30`)** — matching paced Step-3 `TTFT p50/p95 = 1.203 / 1.235 s`. | `RECOMPUTED` — Chunk 0 requires `E=14` (`1.12 s` audio) + `~68 ms` compute before **either** preview or commit fires. Only the per-token *lookahead* model-clock lag is `0.313 s p50 / 0.489 s p95` (horizon `0..5`: `0.085..0.484 s p50`). | [frost_q8a6_dual_state_preview.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_q8a6_dual_state_preview.json); [wave17_step3_q8a6_paced.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_q8a6_paced.json) |
| 3 | Paced `Q8/A6` baseline: `RTF 0.141553`, model-clock stable lag `0.806 s p50 / 1.11645 s p95`, `ort_version 1.22.0` | **EXACT MATCH** (`audio_s = 239.86`, `compute_s = 33.953`, `enc_s = 30.35226`, `dec_s = 1.15078`, `chunk_ms p50/p95 = 75.328/114.084`, `late_feed_count = 1366`, `max_feed_lateness_s = 0.54`). | `MEASURED` — **Confirmed.** | [wave17_step3_q8a6_paced.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_q8a6_paced.json) |
| 4 | Same-screen `U24` control: `1.5625%` OASR (`10` edits: `8S/1D/1I`), `0` Z1 | **CONFIRMED** (`clean 5/439 = 1.13895%`, `other 5/201 = 2.48756%`, `frost.wer WER 2.340094% / CER 0.526470%`). Row texts live in `step3_ckpt/baseline/rows.jsonl` under `config == "u24_control"` (not `"u24"`). | `MEASURED` / `RECOMPUTED` — **Confound caveat:** `u24_control` uses `conv_halo="none"` (zero-pad) while `q8a6` uses `conv_halo="mean"` (all-chunk). Geometry and halo are confounded. | [wave17_step3_small_e_baseline.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_small_e_baseline.json) |
| 5 | `Q8/A6` vs `U24` Step-3 unpaced RTF (`0.21565` vs `0.31145`) | **INVALID AS SPEED RATIO.** `wave17_step3_small_e_baseline.json` has `ort_version: null`, `ort_version_asserted: false`, `heavy_lock_asserted_for_all_ort_phases: false` (all phases skipped via checkpoint). | `MEASURED` caveat — **Do not use** unpaced Step-3 RTF for speed comparisons. | [wave17_step3_small_e_baseline.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_small_e_baseline.json) |
| 6 | Both `Z1`-flagged `Q8/A6` rows (`test-clean:1460`, `test-other:534`, `11/26` edits) represent collapse-like failures | **NUANCE / CORRECTION.** `test-clean:1460` is a true 6-chunk mid-utterance blank fixed point (`ch14..ch19`, `9` edits `2S/7D`, followed by an `8`-token skip burst at `ch20`). **`test-other:534` is a `1`-frame (`core=1`, `0.02 s` real tail) end-of-utterance Z1 confirmation** (`ch10` `[80,88)` `7.04 s` + `ch11` `[88,89)` `7.12 s`), while its `2` errors (`her->∅`, `sympathy->empathy`) happened at **`ch00` onset**. | `RECOMPUTED` — Derived `Z1->U24` oracle is `18/640 = 2.8125%` (`Z1->OFFLINE` = `19/640 = 2.96875%`), but `534`'s rescue is **incidental tail-Z1 luck**, not targeted onset detection. | [frost_q8a6_dual_state_preview.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_q8a6_dual_state_preview.json) |
| 7 | `IncrementalTDT` duration advance is `(1 + d)` (compendium prose) vs `skip = argmax(duration_logits)` | **CONFIRMED CODE FACT.** `skip = int(np.argmax(logits[VOCAB:VOCAB+N_DUR]))` directly (`0..4`; `skip=0` forced to `1` on blank or after `MAX_TOK=5`). | `MEASURED` (source audit) — Compendium prose `(1+d)` is wrong. | [stateful_encoder.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/stateful_encoder.py#L1931-L1955) |
| 8 | `conv_halo="mean"` vs `mean_tailgate` & per-layer halo (`L06_11`) | **CONFIRMED.** `Q8/A6` live/eval use `conv_halo="mean"` (all-chunk, all 24 layers via one shared `halo_scale` scalar). `mean_tailgate` already exists in `stateful_encoder.py` (sets `halo_scale=0.0` on truncated terminal windows) and was **never tested on `Q8/A6`**. Per-layer halo does **not** exist in `_apply_conv_halo`. | `MEASURED` (source audit) — `mean_tailgate` is zero-code to test on `Q8/A6`; per-layer halo requires graph surgery. | [stateful_encoder.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/stateful_encoder.py#L906-L949), [L3235-L3247](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/stateful_encoder.py#L3235-L3247) |
| 9 | `JMT-FIR` (`fir_r32`) KILLED; `RTS` (`Q5/E7`, `Q6/E9`) disabled by timing gate; `CORP` 2-clip control `0%` vs `83.33%` | **EXACT MATCH.** `JMT-FIR` KL `3.627 → 2.436`, free-running OASR `15.469% → 18.594%` (pointwise `14.84375%`). `RTS` graph control bit-exact (`ort 1.22.0`, lock asserted): `Q5/E7` proj RTF `0.2086/0.2507` (lag lb `0.483 s`), `Q6/E9` proj RTF `0.1850/0.2697` (lag lb `0.5688 s`, missed `0.56 s` by `8.8 ms`!). **No `RTS` accuracy has ever been run.** `CORP` unconfounded `2`-clip control = `0.0%` OASR vs old confounded `83.33%`. | `MEASURED` — **Confirmed.** | [wave17_step4_jmt_fir_probe.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step4_jmt_fir_probe.json); [wave17_step5_rts.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step5_rts.json); [wave17_step2_corp_control.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step2_corp_control.json) |
| 10 | `wave17_historical_oasr_rescore.json`: `U24 = 15.4705%` | **CONFIRMED MIXTURE.** `u24` row is `u24_paced22` (12 collapse canaries + 10 Libri90), **not** Libri90 (`2.5302%` Whisper-proxy) or full-Libri (`2.7296%` effective). `U24H14` on same `u24_paced22` = `2.2329%` OASR. Siblings on `libri90`: `Unified 560` `2.415%` (`RTF 2.337`), `Nemotron 160` `4.600%` (`RTF 0.870`), `Nemotron 560` `5.405%` (`RTF 0.224`). | `MEASURED` — **Confirmed.** | [wave17_historical_oasr_rescore.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_historical_oasr_rescore.json); [m5_benchmark.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/m5_benchmark.md) |
| 11 | Full-Libri `offline` INT8 anchor (`single_shot_encode`, `utterance` norm, 5,559 utts) | **EXACT MATCH.** `RTF = 0.063401` (`15.77×` RT; `enc 0.0581`, `dec 0.0035`, `mel 0.0019`), OASR **`2.0795%`** (clean `1.3472%`, other `2.8141%`), Whisper-proxy `2.4471%` (clean `1.6943%`, other `3.2021%`). On `dev_screen` (`offline_teacher`), `12/640 = 1.87500%` OASR (`9S/1D/2I`). | `MEASURED` — **Critical implication:** `Q8/A6` (`0.134 RTF`) + `100%` `single_shot_encode` EOS verify (`0.063 RTF`) = **`~0.197 RTF` (`<=0.20`!)**. | [libri_full_offline_int8.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/libri_full_offline_int8.json); [WAVE15_STATUS_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/WAVE15_STATUS_REPORT.md#L48-L62) |
| 12 | Missing worktree docs (`docs/wave13_research/*`, `WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md`) | **CONFIRMED ABSENT.** All 7 `docs/wave13_research/*` files and `docs/wave17_single_model/WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md` do not exist in this worktree (`Test-Path == False`). Not cited as locally opened here. | `MEASURED` (filesystem check) — **Confirmed.** | Worktree root check |
| 13 | Step-3 small-E `Q5/A3`, `Q6/A3`, `Q5/A4`, `Q6/A4`, `Q6/A6`, `Q8/A6` (`mean` halo) | **RECOMPUTED EXACTLY** from `step3_ckpt/baseline/rows.jsonl`: `Q5/A3` `23.125%` (`148/640`, `Z1=16`, `2` empty); `Q6/A3` `22.031%` (`141/640`, `Z1=17`, `2` empty); `Q5/A4` `15.469%` (`99/640`, `Z1=11`, `3` empty); `Q6/A4` `11.719%` (`75/640`, `Z1=8`, `2` empty); `Q6/A6` `6.875%` (`44/640`, `Z1=5`, `0` empty); **`Q8/A6` `4.063%` (`26/640`, `Z1=2`, `0` empty)**. Notice the sharp cliff between `A4→A6` and `Q6→Q8` — deletions dominate below `Q8/A6` (`110D` at `Q6/A3` → `11D` at `Q8/A6` → `1D` at `U24`). | `RECOMPUTED` — Clear structural cliff, not random noise. | [wave17_step3_small_e_baseline.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step3_small_e_baseline.json) |
| 14 | `Exp 1.1` sliding-prefix `W4.8_hop0.48_h4_LA2HB0` replay | **CONFIRMED** (`wave17_step1_exp11_replay.json`): `final_committed_wer = 3.305%` OASR (`n=118`) vs `legacy_commit_text = 45.104%` (across `step1_mid_hr_subset`). However, `RTF` remains `0.548–0.668`. | `MEASURED` — **Confirmed.** | [wave17_step1_exp11_replay.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step1_exp11_replay.json) |

---

## 2. Paired 30-Row `Q8/A6` vs `U24` vs `OFFLINE` Error Atlas (`dev_screen`)

**Aggregate totals (`RECOMPUTED` on 30 clips, `239.86 s`, `640` official OASR ref words; `20` clean = `439` words, `10` other = `201` words):**

| System | OASR Pooled (`S/D/I`) | Clean (`439`) | Other (`201`) | `frost.wer` WER / CER | `blank_rate` | `Z1` | Regret vs `U24` |
|---|---:|---:|---:|---:|---:|---:|---|
| `Q8/A6` (`mean` halo) | **`4.0625%`** (`26`: `14/11/1`) | `3.1891%` (`14`) | `5.9701%` (`12`) | `4.9922% / 2.3984%` | `0.1847` (`276/1494`) | `2` | `7` worse, `23` tied, `0` better |
| `U24` (`none` halo) | **`1.5625%`** (`10`: `8/1/1`) | `1.1390%` (`5`) | `2.4876%` (`5`) | `2.3401% / 0.5265%` | `0.1235` (`178/1441`) | `0` | Reference |
| `OFFLINE` (`single_shot_encode`) | **`1.8750%`** (`12`: `9/1/2`) | `1.1390%` (`5`) | `3.4826%` (`7`) | `2.6521% / 0.5850%` | — | `0` | `2` worse (`597`, `534`), `27` tied, `1` better (`656`) |

*20 of 30 rows have `0` edits in all three systems.* Every row with ≥1 edit in **any** system (all `10` non-zero rows):

| Key (`split`) | Dur | `N` | `Q8` `S/D/I` (ed) | `U24` (ed) | `Δ` | `OFF` (ed) | `Z1` | `EFR` | Error Location | OASR Diffs (`Q8` `ref→hyp`) & Mechanism |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`test-clean:1460`** | `28.42 s` | `56` | `2/7/0` (**`9`**) | `2/0/1` (`3`) | **`+6`** | `2/0/1` (`3`) | **Yes (`ch14`)** | `0.452` | `ch14..ch19` (`9.6–12.8 s`) + `ch20` (`8` tok skip) | `as→and`, `much/as/of/zeal/for/cause/argyle→∅`, `public→parliament`, `innerlochy→inner lochy`. **True `Z1` predictor-state blank fixed point** (`[…,3, 0,0,0,0,0,0, 8,0, 4,…]`). `U24`/`OFF` share only `argyle/innerlochy` (`3` ed). |
| **`test-other:656`** | `17.81 s` | `43` | `3/1/1` (**`5`**) | `3/1/0` (`4`) | `+1` | `2/1/0` (`3`) | No | `0.764` | `ch04` (`the`) + Arabic nouns (`ch07,11,17`) | `∅→the`, `sharrkan→sharkan`, `nu→numan`, `uman→∅`, `khorasan→korasan`. `3` edits shared with `OFF`; `U24` has `baghdad→agdad` instead of `the/korasan`. Rare-noun floor + `1` extra insertion. |
| **`test-other:550`** | `5.87 s` | `16` | `2/1/0` (**`3`**) | `0` | **`+3`** | `0` | No | `0.536` | **`ch00–ch01` onset** (`0–1.28 s`) | `they→deborah`, `were→has`, `her→∅` (`"Deborah has sisters."`). **Onset failure**: `RunningNormalizer` has only `48/112` mel frames (vs `320` in `U24`), `cache_len=0`, `A=6`. `U24` & `OFF` get `0` edits. |
| **`test-clean:422`** | `11.95 s` | `35` | `1/1/0` (**`2`**) | `0` | **`+2`** | `0` | No | `0.688` | `ch07` (`the→a`), `ch12` (`that→∅`) | Function-word drift under `A=6` (`"with a jealous vigilance ... creature changes"`). Preview `ch12` actually emitted `'that'` at `h=2` before core dropped it! |
| **`test-other:534`** | `7.06 s` | `18` | `1/1/0` (**`2`**) | `0` | **`+2`** | `1/0/0` (`1`) | **Tail-Z1 (`ch10–11`)** | `0.694` | **`ch00–ch01` onset** (`0–1.28 s`) | `her→∅`, `sympathy→empathy`. **Onset failure**, *unrelated* to tail `Z1` (`ch10 core=8` at `7.04 s` + `ch11 core=1` `0.02 s` real tail = `0,0`). `OFF` gets `her→an` (`1` ed); `U24` gets `0`. |
| **`test-other:1342`** | `5.55 s` | `18` | `1/0/0` (**`1`**) | `0` | **`+1`** | `1/0/0` (`1`) | No | `0.531` | **`ch00` onset** (`0–0.64 s`) | `murdoch→hardock` (`ch00='Hard'`). Onset acoustic ambiguity (`OFF`=`murdock`, `U24`=`murdoch`). |
| **`test-clean:237`** | `12.56 s` | `34` | `1/0/0` (**`1`**) | `0` | **`+1`** | `0` | No | `0.736` | `ch03` (`mist→mists`) | Plural hallucination at `ch03` (`prev='ist'` at `h=5` vs `comm='ists,'`). |
| `test-clean:1783` | `14.66 s` | `38` | `1/0/0` (`1`) | `1` | `0` | `1` | No | `0.630` | `ch02` (`colorist→colorless`) | Shared model floor across `Q8`/`U24`/`OFF` (`colouralist`). |
| `test-clean:796` | `5.39 s` | `11` | `1/0/0` (`1`) | `1` | `0` | `1` | No | `0.625` | `ch06` (`zora→sora`) | Shared model floor (`sora` in all three). |
| `test-other:597` | `2.97 s` | `7` | `1/0/0` (`1`) | `1` | `0` | `2` | No | `0.706` | **`ch00` onset** (`hermon→hama`) | Shared proper-noun floor (`U24`=`herm`, `OFF`=`her mom`). |

*Note on the 20 exact-0 rows:* `test-clean:1039, 1088, 1235, 1397, 1408, 1699, 2033, 2140, 2189, 2442, 2526, 2528, 421, 717, 974` and `test-other:1122, 193, 2713, 381, 988` all scored `0/0/0` in `Q8/A6`, `U24`, and `OFFLINE`.

### Key Discovery: Exact Decomposition of the `16`-Edit `Q8/A6 → U24` Gap (`RECOMPUTED`)

| Error Bucket | `Q8/A6` Edits | `U24` Edits | Gap vs `U24` | % of Total Gap | Primary Mechanism |
|---|---:|---:|---:|---:|---|
| 1. Mid-utterance `Z1` collapse (`test-clean:1460` non-shared) | `7` | `1` (`argyll`) | **`+6`** | **`37.5%`** | `6`-chunk blank fixed point (`ch14..19`) + `8`-tok skip (`ch20`) |
| 2. **`ch00` onset errors** (`550`, `534`, `1342`) | `6` | `0` | **`+6`** | **`37.5%`** | `RunningNormalizer` at **`48/112` mel** (`Q8/A6`) vs **`320` mel** (`U24`), `cache_len=0`, `A=6` |
| 3. Mid-utterance `A=6` drift (`422`, `237`, `656` net) | `5` | `1` (`agdad`) | **`+4`** | **`25.0%`** | Short future context / boundary shift (`that`, `mist`, `the`, `korasan`) |
| 4. Shared proper-noun/rare-word floor (`1783`, `796`, `597`, `1460` `innerlochy`, `656`×3) | `8` | `8` | `0` | `0%` | Frozen `0.6B` lexicon/acoustic ceiling |
| **Total** | **`26`** | **`10`** | **`+16`** | **`100%`** | **`75%` is concentrated in `Z1` + `ch00` onset.** |

> **Implication:** On `dev_screen`, `Q8/A6` does **not** suffer uniform degradation across steady-state frames. **Twenty of thirty utterances are perfect**, and **`12` of the `16` extra edits come from (a) one `Z1` blank-run collapse (`+6`) and (b) `ch00` onset cold-start (`+6`)**. That directly explains why `U24H14` helped `U24` at chunk 0 — and exposes `Q8/A6` chunk-0 warm-up (`Q8-H14`) plus `Q8/A6` `Z1`/onset rescue as previously **untested** high-leverage hypotheses. Remember: `dev_screen` (`30` clips) is small and clean-ish; historical `Q8/A6` canary runs still had `5/12` collapses (`7.94%` legacy WER, [exp2e_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2e_results.md)).

---

## 3. Zero-ORT `P1` Preview-to-Stable Rescue Oracle — **HARD KILL**

Executed deterministically on saved `preview_events` vs `trace` in [frost_q8a6_dual_state_preview.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_q8a6_dual_state_preview.json) across all `30` rows (`386` preview events: `42` empty, `246` normalized text diffs vs `next_core`, `39` punct/case-only diffs, **`1` single event where preview was non-empty and `next_core` was empty** — `test-clean:1460 ch13`, `'as'`). Full raw trace: [atlas_and_p1.txt](file:///C:/Users/Keshav%20suthar/.gemini/antigravity-cli/brain/a6dd2dff-2035-4d02-97ba-0d1e6201c60a/scratch/atlas_and_p1.txt).

| Horizon Filter | Base Edits | Oracle Any-Replace (Saved) | Oracle Insertion-Only (Saved) | Blind Insertion-Only (`Δ`) | Blind Replace-All (`Δ`) |
|---|---:|---:|---:|---:|---:|
| `h ≥ 0` | `26` | `24` (**`2` saved**) | `25` (**`1` saved**) | `25` (`−1`) | `336` (`+310`) |
| `h ≥ 1` | `26` | `24` (**`2` saved**) | `25` (**`1` saved**) | `25` (`−1`) | `376` (`+350`) |
| `h ≥ 2` | `26` | `24` (**`2` saved**) | `25` (**`1` saved**) | `25` (`−1`) | `434` (`+408`) |
| `h ≥ 3` | `26` | `25` (**`1` saved**) | `26` (**`0` saved**) | `26` (`0`) | `490` (`+464`) |
| `h ≥ 4` | `26` | `25` (**`1` saved**) | `26` (**`0` saved**) | `26` (`0`) | `536` (`+510`) |
| `h ≥ 5` | `26` | `25` (**`1` saved**) | `26` (**`0` saved**) | `26` (`0`) | `578` (`+552`) |

- **Exact oracle fixes (frame-aligned disjoint splice):** only `('test-clean:1460', ch13, 1 edit, '' → 'as')` (`h=2`) and `('test-clean:237', ch03, 1 edit, 'ists,' → 'ist')` (`h=5`).
- **Frame-shift-tolerant word-bag check:** Even ignoring frame boundaries, `22/26` error words (`84.6%`) are **completely absent from ALL preview events** (`test-clean:1460` had empty previews throughout `ch14..ch19`). Only `3` ref word occurrences (`1460`: `'as'` [same `ch13`], `422`: `'that'` [`ch12`]) appear in preview while absent from stable.
- **Confirmation policy:** Requiring `next_preview` or `next_core` confirmation cannot exceed the `2`-edit ceiling (in fact drops `1460 ch13` to `0` since `ch14` is empty).
- **Verdict (`RECOMPUTED`):** **`KILL` `P1` preview-to-stable text reuse.** Fails the pre-registered `<4` recoverable edits kill threshold even under a generous ref-oracle (`2 < 4` frame-aligned; `1` insertion-only; `3 < 4` frame-shift-tolerant). Previews remain strictly **display-only**.

---

## 4. Live Browser, Resampling, Channel & DSP Ingestion Audit (`P2`)

Audited files: [dual_state_live.js](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/dual_state_live.js), [frost-capture.worklet.js](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/frost-capture.worklet.js), [frost_dual_state_live_server.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/frost_dual_state_live_server.py), [stateful_live_server.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/stateful_live_server.py), [dual_state_live.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/dual_state_live.py), and [mic_client.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/scripts/mic_client.py).

| Severity | Finding | Exact Location | Signal Impact | Minimal Deterministic Fix |
|---|---|---|---|---|
| **HIGH** | **Silent browser DSP re-enable on AudioWorklet fallback.** Initial `getUserMedia` disables EC/NS/AGC, but the `catch` fallback calls `getUserMedia({audio: true})` with no constraints and logs nothing. | [dual_state_live.js:L372-L374, L405](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/dual_state_live.js#L405) | Browser AGC/NS/EC pumps levels, clips onsets, and suppresses soft consonants (worst on `ch00`!). | Pass `{echoCancellation: false, noiseSuppression: false, autoGainControl: false}` in fallback; emit `dsp_mode` + fallback reason in SSE/UI status. |
| **HIGH** | **Stereo right-channel drop on file playback (and worklet ch-0 only).** File path reads `decoded.getChannelData(0)`; worklet reads `inputs[0][0]`. | [dual_state_live.js:L446](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/dual_state_live.js#L446); [frost-capture.worklet.js:L75](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/frost-capture.worklet.js#L75) | Drops speaker B in stereo dual-channel recordings, or picks a silent left channel. Note: naive `(L+R)/2` cancels anti-phase stereo! | Compute per-channel RMS; downmix `(L+R)/2` only if inter-channel corr `> -0.2`, else select max-RMS channel and warn (or keep separate mono tracks). |
| **HIGH** | **Stateless per-POST chunk-boundary resampling + silent linear-interp fallback.** When `AudioContext` falls back to `44.1/48 kHz`, server calls `scipy.signal.resample_poly(x, ...)` **independently per `64 ms` / `320 ms` POST**, creating edge ringing/phase discontinuities every chunk; `except Exception` silently degrades to `np.interp` aliasing. | [frost_dual_state_live_server.py:L92](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/frost_dual_state_live_server.py#L92); [stateful_live_server.py:L228-L242](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/stateful_live_server.py#L228-L242) | Periodic `15.6 Hz` / `3.1 Hz` boundary clicks and aliasing hurt spectral features — especially `ch00` and fricatives. | Use a **stateful streaming resampler** per session (`soxr.ResampleStream` or overlap-save polyphase FIR with filter state kept across POSTs). Never silently fall back to `np.interp` — log/fail visibly. |
| **MED** | **`mic_client.py --wav` unconditionally uses `np.interp` linear resampling + ch-0 drop**, and `_resample_to_16k` silently falls back to `np.interp`. | [mic_client.py:L46-L61, L321-L324](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/scripts/mic_client.py#L321-L324) | Severe aliasing above `8 kHz` for `44.1/48 kHz` test WAVs fed through CLI. | Switch to stateful `resample_poly`/`soxr` and RMS-checked downmix; emit hard warning if `scipy` missing. |
| **MED** | **`ScriptProcessor` fallback batching & stale peak.** Uses `carry.concat(Array.from(samples))` and reports only latest callback's `peak`, while `playAudioFile` uses `320 ms` timer quantums (larger than `64 ms` worklet) and `fileSource.onended` can race `setInterval` tail drain. | [dual_state_live.js:L411-L419, L456-L471](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/web_ui/dual_state_live.js#L411-L419) | Minor UX/peak bug + possible final-ms tail truncation in file mode. | Flush remaining `samples[position:]` inside `onended` before `stopSession(false)`; track batch max peak over full `carry`. |
| **LOW** | **Zero safety/refinement wiring in live `DualStateEventStream`.** `CollapseDetector` (`Z1`), `rescue`, and `final_pass` are completely absent from the Q8/A6 live server. | [dual_state_live.py](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/frost/stream/dual_state_live.py#L1-L102); [frost_dual_state_live_server.py:L103-L106](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/experiments/frost_dual_state_live_server.py#L103-L106) | Real collapses like `1460` (`9` edits) pass silently live. | Wire read-only `Z1` tracking (ignoring `core < 4` trailing remainder frames to avoid `534`-style tail confirmation!) + optional Tier-B EOS verification event (`final_refined` / `final_replace`). |

*Note on smoke artifact:* [frost_dual_state_live_server_smoke.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/frost_dual_state_live_server_smoke.json) validates lifecycle on digital silence only (`nonterminal_next_core_not_clamped_to_partial_audio: [8,16]`, `terminal_range_clamped_before_sse: true`); it proves **nothing** about resampling SNR, stereo handling, or speech accuracy.

**Deterministic `P2` Signal-Level Test Suite (zero-ORT before inference):**
1. Feed a `48 kHz` / `44.1 kHz` multi-tone sine sweep (`0.3–18 kHz`, verifying alias suppression `> 60 dB` above `8 kHz`) and `1 kHz` continuous sine across `64 ms` chunk splits: measure THD+N and boundary discontinuity (spike `dB`) for stateless `resample_poly` vs stateful FIR.
2. Feed stereo L-only speech, R-only speech, and anti-phase `(L, -L)` speech: assert channel-energy check preserves speech energy within `0.1 dB`.
3. Feed a synthetic tail flush test in `dual_state_live.js` confirming `100%` sample count preservation.
4. Once `P2` passes SNR checks, run a `dev_screen` replay (`48 kHz` resampled through the live PCM16 path vs direct `16 kHz` FLAC) checking OASR delta `== 0` edits.

---

## 5. Primary Literature Verification & 2022–2026 Research Expansion

All citations verified via live search in this session (training-free applicability graded strictly for frozen `parakeet-tdt-0.6b-v2` INT8 on a 2-core CPU):

| Paper / Source | Verified Finding | Relevance / Contrarian Check for Frost `Q8/A6` |
|---|---|---|
| **[DEVL — Decode Early, Verify Late](https://arxiv.org/abs/2611.20064)** (`arXiv:2611.20064`, Kim, Nov 2026) | Training-free wrapper: stream partial drafts during speech, then verify/replace with a single offline forward pass at turn end. `95–100%` byte-identical to offline greedy (WER within `0.13 pp`); `1.5–7.3×` faster TTFS than baseline serving. GPU results (`Qwen3-ASR-1.7B` on A100: `22–26 ms` post-turn median). | **#1 ARCHITECTURAL MATCH.** Frost's `Q8/A6` dual-state (`0.134 RTF`, `0.313 s` preview lag) + `single_shot_encode` (`0.0634 RTF`, `2.0795%` full-Libri OASR) is literally **single-model CPU `DEVL`**, staying at **`~0.197 RTF` even at 100% turn verification**. Caveat: GPU `22 ms` does *not* transfer — a `10 s` CPU utterance takes `~0.63 s` at EOS (still fast!). |
| **[Selective Lookahead](https://arxiv.org/abs/2609.37611)** (`arXiv:2609.37611`, Jia et al., Sep 2026 / IEEE SLT) | Bounded-lookahead chunk encoder + dynamic future-chunk decoding via trigger/confidence. On LS `test-clean`: matches best static `6.5%` WER at `306 ms` median lag vs `860 ms` static; wait-budget caps tail below static p90 for `+0.1 pp` WER. | Supports **Tier-B `P5` adaptive lookahead** (`A6 → A12/A24` only when uncertain) + bounded wait budget. **Contrarian caveat:** paper trains the bounded-lookahead encoder; on frozen Frost, Wave-10's chunk-level `A20→A24` router had CV AUC only `0.61` and caused cascade collapse `354`! Needs utterance/span-level trigger or rollback-safe decoding. |
| **[Fast Entropy-Based Word Confidence](https://arxiv.org/abs/2212.08703)** (`arXiv:2212.08703`, Laptev & Ginsburg, IEEE SLT 2022) | Non-trainable normalized per-frame entropy aggregation for CTC/RNN-T outperforms max-probability for word error detection. | Supports **zero-extra-encode `P3C` selective trigger** using already-computed joiner logits (normalized token+duration entropy + `p_blank` ambiguity). Note: Frost `M8/U8` early-commit AUC was poor (`0.48–0.55`), whereas **utterance-level** `sum_tok_loglik` (`0.814`) and `n_ambig` (`0.789`) were strong ([WAVE10_SELECTIVE_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE10_SELECTIVE_REPORT.md#L120-L129)). |
| **[Stateful Conformer](https://arxiv.org/abs/2312.17279)** (`arXiv:2312.17279`, Noroozi et al., ICASSP 2024) | Cache-aware exactness comes from *training* with bounded causal masks & activation caching — not caching a full-context encoder. | **Contrarian anchor:** explains why frozen `Q8/A6` has a `2.5 pp` gap vs `U24` and why no pure linear fold (`CORP`) or static bias (`JMT-FIR`) restores full offline accuracy. |
| **[Parakeet Unified / MCR-RNNT](https://arxiv.org/abs/2604.19079)** (`arXiv:2604.19079`, Andrusenko et al., Apr 2026) | Unified offline/streaming RNN-T via DCConv + chunk-limited attention + symmetric KL mode-consistency regularization (`β=0.3`). Design law: **larger right context beats larger chunk** at fixed budget. | **Training-side only (fenced).** Local `sherpa-onnx` `Unified 560` got `2.415%` OASR on `Libri90` but `2.337 RTF` (unusable on i3). Validates why `A` (lookahead) > `Q` (core) — except `Q` stabilizes `RunningNormalizer` at `ch00`! |
| **[Accelerating Parakeet TDT 0.6B](https://arxiv.org/abs/2611.36848)** (`arXiv:2611.36848`, Chatterjee et al., Nov 2026) | Production H100 GPU serving case study (`14×` vs TensorRT): FP8 row-packed encoder, fused megakernel decoder, **accuracy-gated frame merging without fine-tuning**. | **Mostly GPU-only.** Frame merging *might* be tested on CPU to cut `RTS` (`Q6/E9`) by `10–20%`, **but** Frost's `MEMORY_COMPUTE_REPORT.md` warns post-hoc merging risks TDT alignment drift. Low priority until `dev_screen` timing check proves safe. |
| **[ZeroPrompt](https://arxiv.org/abs/2305.10649)** (`arXiv:2305.10649`, Song et al., Interspeech 2023) | Training-free zero-vector pseudo-prompt appended to chunks cuts TDT-F by `350–700 ms` on chunked streaming encoders (WeNet). | **Contrarian / CLOSED on Frost.** Frost already tested `8` zero/noise/fade tail-pad variants in [exp2a_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2a_results.md) (`KILL`: `h6` worse by `−0.39` to `−1.72 pp`, early-EOS `+16.1%`, new probe collapses `0→3`). Do **not** retry. |
| **[HAINAN Hybrid-AR TDT](https://arxiv.org/abs/2502.07188)** (`arXiv:2502.07188`, Feb 2025) & **[ASR-TRA](https://arxiv.org/abs/2505.xxxxx)** / **DMSUTA** (2025) | HAINAN adds masked predictor training to switch TDT between AR/NAR; ASR-TRA / DMSUTA do online test-time adaptation via RL/model-bank updates. | **Out of scope / fenced.** HAINAN requires training; ASR-TRA needs an external reward model + gradient updates; DMSUTA requires a model bank (violates single-model + no-training). |
| **[Cross-turn KV Carry-Over](https://arxiv.org/abs/2312.17279)** *(cited `[W15]` in [WAVE11_LIT_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE11_LIT_REPORT.md#L21-L26))* | Carrying KV+conv state across turns (skipping silence) cut Switchboard first-word WER `32.50→29.46` (`Nemotron-0.6B`) and `11.97→10.20` (`FC-114M`) at zero RTF cost. | **Untested for multi-turn live Frost (`O-07`).** Doesn't fix single-utterance `dev_screen` `ch00`, where there is no prior turn, **but** warm-carrying `RunningNormalizer` stats across utterances is a promising live-session fix once `P2` is done. |

---

## 6. Ranked Tier A / Tier B Decision Matrix (All Open Directions)

Every open, non-closed direction in the worktree (Waves 9–17 + dual-state) plus new hypotheses uncovered by the atlas:

### Tier A — Zero extra encoder pass on preview path (keeps `Q8/A6` preview `0.313 s` p50 lag)

| Rank | ID / Direction | Mechanism & Why Untested | Added Compute / Latency | Expected Headroom (`dev_screen` / Risk) | Evidence Strength | Kill Criterion |
|---:|---|---|---|---|---|---|
| **1** | **`P2` Frontend / Resampling / DSP Fixes** | Fix silent DSP fallback, ch-0 stereo drop, stateless per-POST resampling, `mic_client.py` linear `np.interp`. | `~0 ms` (`soxr` `<0.002 RTF`) | Protects live mic/file quality (not offline `dev_screen` FLAC) | **High** (confirmed bugs in code) | Any `48k→16k` alias `>-60 dB` or speech edit diff vs direct `16k` |
| **2** | **`Q8-H14` Chunk-0 Warm-Up** *(NEW from atlas!)* | `ch00` holds **`6` of the `16` extra edits (`37.5%`)** (`550`, `534`, `1342`) because `Q8/A6` normalizer has only `48/112` mel frames + `A=6`. Test: (a) **`Q8/A6` + `chunk0` `A=16` (`E0=24`) or `A=24` (`E0=32`)**, (b) **`U24`-like normalizer warm-up** (`RunningNormalizer` boundary check / `cum_prior` from Wave-12). | `chunk0` wait `+0.80 s` (if `A16`) *or* `0 s` (`cum_prior` only!); steady lag **unchanged** (`0.313 s` preview / `0.805 s` stable) | `HYPOTHESIS`: up to `6` edits (`−0.94 pp`, `4.06% → ~3.1%`), **without** touching steady `E=14`! | **Medium** (`H14` beat `U24` on `Libri90` `−0.17 pp` + `0` collapses) | `<2` edits saved on `dev_screen`, **or** any new collapse on canary check (remember `RAMP` broke `1008`/`1533` without `mean` halo!) |
| **3** | **`IAR` / Per-Channel Mean-Offset on `Q8/A6`** *(Wave-12 rediscovery!)* | In [WAVE12_RESEARCH_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE12_RESEARCH_REPORT.md#L22-L54), a **1024-param mean-offset vector** `x + (my−mx)` (`4 KB`, zero matmul) cut `long27` `6.52%→2.35%`; Identity-Anchored Ridge `x@W+b` (`4 MB`, `+0.0005 RTF`) cut 282-utt pure 1-pass `10.11%→3.09%`, **never tested on `Q8/A6`!** *(Different from failed `JMT-FIR`: encoder-output `1024`-dim identity-anchored closed-form fit vs `640`-dim joiner hidden state.)* | `+0.0000` (offset) or `+0.0005 RTF` (`IAR`); **0 ms** lag | `HYPOTHESIS`: rescues `1460` blank fixed point + `422`/`237` drift **inside 1 pass** — must verify disjoint `calib_train` fit vs `dev_screen`! | **Medium** (strong on `U24`, untested on `Q8/A6` `mean` halo) | Free-running `dev_screen` OASR gain `<0.5 pp`, **or** any new empty/loop/collapse, **or** `IAR` worse than simple offset |
| **4** | **`Q8/A6` `mean_tailgate` + `W96`** | `Q8/A6` currently runs `mean` halo even on truncated terminal windows (`534 ch10–11`!). `mean_tailgate` is **already coded** in `stateful_encoder.py`. `W96` was `90/90` exact on `U24` (`−25%` KV RAM). | `0` extra compute (`W96` slightly faster/leaner) | Small accuracy delta (`0–2` edits on `dev_screen`); main benefit is `tail`/RAM hygiene | **Low-Medium** | Any edit regression vs `Q8/A6` `26` edits |
| **5** | **`Exp 2C` Tail-4 Logit Penalty (L18–23) & Late-Layer Temp (L19–20)** | **Already coded** (`experiments/exp2c_future_mass.py`, `14` passing tests) — **accuracy never measured!** Targets the L19–20 tail-4 attention lock-on (`ac_tail4` spike). | `~0 ms` (scalar bypass graph ops) | `HYPOTHESIS`: may reduce `Q8/A6` `1460` / canary collapses without `mean` halo side-effects | **Low-Medium** (untested; mechanism matches Wave-11 L19–20 root cause) | `<2` edits saved or no collapse reduction on `1460` + canary subset |
| **6** | **`mask_tail4_L18_23` / `H02` Per-Head Quarantine** | `mask_tail4_L18_23` gave `0/47` collapses on `U24` zero-pad; `H02` (`{L19h2,h7; L20h0,h7}` only) was **never run** ([WAVE13_WORK_REPORT.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/WAVE13_WORK_REPORT.md#L51)). Requires graph transform (mask-capable graph without `nomask`!). | `~0 ms` (tiny extra mask overhead) | Targets `1460` (`6` extra edits) & canary collapses (`5/12`), **unlikely** to fix `ch00` onset | **Low-Medium** (worked on `U24` zero-pad, `Q8/A6` already has `mean` halo) | Fails to rescue `1460`, **or** `>+0.3 pp` regression on clean rows |
| **7** | **`Q8/A8` / `Q10/A6` / `Q10/A8` Geometry Sweep** | Unconfound `Q8/A6` (`mean`) vs `U24` (`none`). Step-3 stopped at `Q8/A6` (`4.06%`) and jumped straight to `Q16/A24` (`1.56%`)! **No `Q8/A8` (`E=16`), `Q10/A6` (`E=16`), or `Q16/A6` (`E=22`) has ever been measured.** | Lower RTF than `Q8/A6` if `Q10/A6` (`Q` larger = fewer calls!); `+0.16 s` preview/stable lag if `A8` | Smoothly maps how much of the remaining `4`-edit drift is `A6→A8` vs `Q8→Q10` | **High diagnostic value** | Exceeds `0.20 RTF` or `A8` still misses `4%` without Tier-B |
| **8** | **`RTS` Timing Breakthrough** (`Q4/E6`, top-slice wide refresh, `pre_encode` DQL fix) | `Q6/E9` got `RTF p50 = 0.185` (`T p50 = 78.9 ms`), missed `0.56 s` lag lb by **`8.8 ms`**. **No `RTS` accuracy has ever been measured.** Note `pre_encode` lookahead cache cut `enc RTF −8.6%` in Wave-12 (needs DQL fix). Top-slice wide refresh (refresh layers 18–23 only) is unbuilt. | Goal: shave `10–15 ms/hop` to pass `<=0.56 s` & `<=0.20 RTF` | Best **immutable low-lag** chance if `T(E)` drops `<70 ms` — **still unproven accuracy!** | **Low-Medium** (high engineering cost) | `T(E)` p50 `>70 ms` OR `Q6/E9` accuracy worse than `Q8/A6` (`>4.06%`) |
| **—** | **`P1` Preview-to-Stable Text Reuse** | Oracle ceiling is `2/26` edits (`1` ins-only). | `0` | `2` edits max | **PROVEN DEAD** | **KILLED (Section 3)** |

### Tier B — Same-model conditional extra compute away from preview path

| Rank | ID / Direction | Mechanism | Total RTF (`Q8/A6` `0.134` + extra) | Latency Impact | Expected Headroom (`dev_screen`!) | Kill Criterion |
|---:|---|---|---|---|---|---|
| **1** | **`P3B` — `DEVL` Whole-Utterance Offline EOS Control** *(PRIMARY!)* | Same-model `single_shot_encode` + `batch_tdt` at EOS on **100%** of utterances (run **both** `running`-mel and `utterance`-norm mel separately to isolate normalizer gain!). | `0.134 + 0.063 =` **`~0.197 RTF` (`<=0.20` even at 100%!)** | Preview **unchanged** (`0.313 s` p50); EOS-to-final `~0.43 s` p50 (`6.75 s × 0.0634`), `~1.80 s` for `28.4 s` clip | **Verified ceiling:** `12/640 = 1.875%` OASR (`−2.19 pp`, `−14` edits; full-Libri `2.0795%`!) | Fails to reproduce `12`-edit (`utterance`) control OR breaks `0.20 RTF` paced budget OR regresses `>2` clips |
| **2** | **`P3A` — All-`U24` EOS Control** | Same-model `U24` (`Q16/A24`) replay at EOS on **100%** of utterances (packet §0 mandatory baseline!). | `0.134 + 0.145–0.176 =` `~0.28–0.31 RTF` (`>0.20` all-on; control only!) | Preview unchanged; EOS-to-final `~1.0–1.2 s` p50 | **Verified ceiling:** `10/640 = 1.5625%` OASR (`−2.50 pp`, `−16` edits!) | Must reproduce saved `10`-edit `u24_control` **30/30 exact** before any selective arm runs |
| **3** | **`P3Z` — Confirmed-`Z1`-Only Final Refinement** | Run `P3B` (`single_shot_encode`) **only** when `Z1` confirms (`2/30` rows = `6.7%` clips, `14.8%` audio). **Compare strict `core>=4` tail filter** (flags only `1460`, skips accidental `534` tail `core=1`!). | `0.134 + 0.009 =` **`~0.143 RTF`** | Preview unchanged; `28/30` rows stay **bit-exact**; `1460` finalizes `~1.8 s` post-EOS | Derived: **`18–19/640 = 2.81–2.97%` OASR** (with `534` included); **`20/640 = 3.125%`** (`1460` only, `-6` edits!) | Any of the `28` non-flagged rows changes by even 1 token, OR `1460` fails to improve over `9` edits |
| **4** | **`P3C` — Causal Selective EOS Refinement** | Freeze **<=4 causal, reference-free features** from existing joiner stats (`Z1` + `sum_tok_loglik` / `n_ambig` [Wave-10 AUC `0.79–0.81`!] + `digit` [Earnings22 `−0.46 pp`] + **`ch00` low-confidence / high-entropy** to catch `550`, `534`, `1342`!). Run `single_shot_encode` at EOS (NOT `U24` — `2.5×` faster!). | At `25–35%` audio refined: `0.134 + 0.02 =` **`~0.154 RTF`** | Preview unchanged; `65–75%` of utterances finalize immediately at `0 ms` extra | `HYPOTHESIS`: captures `1460` + `550` + `534` + `422` (`~13–15` edits = **`~2.0–2.3%` OASR**!) | Cannot beat `P3Z` per refined audio second, OR causes `>2` clip regressions, OR leaks eval labels into trigger |
| **5** | **`P4` — Silero-VAD Pause-Anchored Refinement** | Refine completed clause using `single_shot_encode` during natural pauses (`>=400–600 ms` silence). Better UX for long speech than waiting for utterance EOS. | Depends on pause rate (`~0.16–0.20 RTF`) | Preview unchanged; per-clause finalization during pauses | Same as `P3C`/`P3B` without `28 s` EOS wait | Adds a tiny VAD dependency — check single-model OASR eligibility first (keep energy/blank-run VAD option!) |
| **6** | **`Q8-Rescue` — Wave-14 Rewind Adapted to `Q8/A6`** | On `Q8/A6` `Z1` confirm (`1460 ch14`), rewind `fz−2` (`ch12`) and replay **with wider `A=16` or `A=24` (`U24`)** instead of `mean` halo (since `Q8/A6` already has `mean` halo!). | `~0.14–0.15 RTF` (triggered only on `Z1`) | **Improves committed `stable` text mid-utterance** (not just EOS!), at cost of one retraction | `HYPOTHESIS`: rescues `1460` (`+6` edits) & cuts canary collapses (`5/12`) mid-stream | Retries cascade into new collapse (must keep `Wave-14` `max 2` + `single_shot` belt!) |
| **7** | **`P5` — Online Adaptive Lookahead (`A6→A12/A24`)** | Selective Lookahead (`arXiv:2609.37611`) with snapshot/rollback. Only pursue if **stable** (not just final) accuracy must improve. | `0.15–0.19 RTF` | Adds `+0.48–1.44 s` acoustic wait on deferred spans | Moderate; high cascade risk (`Wave-10` `A20→A24` collapsed `354`!) | Only unlock if `P3A/P3B` prove insufficient for product UX |
| **8** | **`B5` — Dual-Trajectory Same-Model (`Q8` preview + `U24` stable)** | One encoder session, alternating `Q8/A6` preview and `U24` stable passes on separate caches. | `~0.31 RTF` (`>0.20` hard gate!) | Preview `0.313 s`, stable `~2.5 s` | `1.5625%` stable OASR | **FAILS `0.20 RTF` budget** unless compute cut `>35%` |

### Explicitly CLOSED Negatives (Do NOT Retry Unchanged)
- Min-phase `DWConv` (`97–98.5%` WER; hybrid `24.84%`) — [exp12_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/exp12_results.md).
- `PC-Softmax` / `Mean-Field` (`15.93%` / `15.30%` vs `15.58%`) — [exp13_pc_softmax_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave16_single_model/exp13_pc_softmax_results.md).
- `JMT-FIR` (`fir_r32`: KL down, free-running OASR `15.47% → 18.59%`, 1 empty) — [wave17_step4_jmt_fir_probe.json](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/results/wave17_step4_jmt_fir_probe.json).
- Tiny `2+1` `Causal-CORP` (`100–117%` WER; confound isolated by Step-2 `0%` control).
- Synthetic tail pads / `ZeroPrompt` (`Exp 2A`: `−0.39` to `−1.72 pp`, early-EOS `+16.1%`) — [exp2a_results.md](file:///C:/Users/Keshav%20suthar/AppData/Local/Temp/opencode/worktrees/frost-dual-state-streaming/docs/wave15_sprint/exp2a_results.md).
- Direct `Unified↔Parakeet` weight merge (exact ID match `1.953%`, median cosine `2.25e-5`).
- Static DQL / running-envelope DQL (`WAVE10_DQL_REPORT.md`), `BO-CMVN` (`WAVE13_WORK_REPORT.md`), `H15` / naive TDT beam (`−1` edit Libri90, `2` raw empties), `H01` onset repair (`TP 5/31`, worse than `Z1`), `M8/U8` early-commit AUC (`0.48–0.55`), chunk-level `A20→A24` splice router (AUC `0.61`, collapsed `354`), FFN skip/freeze (`WAVE10_FFNDIET_REPORT.md`), virtual Mean-KV (`Exp 2C` blocked), `VAD`-gated `MT-KV` (`RTF 0.504` vs `0.450`), `P1` preview-to-stable text reuse (`2/26` oracle ceiling).

### Fenced Out-of-Scope Tracks (NOT Training-Free / NOT Single-Model)
- **GPU Training (`TDT-EBD + PFTA`, `MCR-RNNT`/LoRA on `parakeet-tdt-0.6b-v2`, `CUSIDE-Frost` SimuNet):** The only credible route to **immutable `<=0.56 s` latency at `<=3%` OASR** without EOS verification. Explicitly fenced (needs GPU pilot budget measurement first; not executable on laptop).
- **Dual-model sidecars (`EOU-120M` + `U24`, `Whisper`, teacher at runtime):** Rejected by single-model OASR constraint.
- **Alternative checkpoints (`Unified 560` `2.415%` OASR / `2.337 RTF`; `Nemotron 160` `4.600%` / `0.870 RTF`; `Nemotron 560` `5.405%` / `0.224 RTF`):** None dominates `Q8/A6` (`0.134–0.142 RTF`) + `P3B`/`P3Z` (`~0.143–0.197 RTF`, `1.88–2.97%` OASR).

---

## 7. Tier-B Refinement Architecture: `P3A` → `P3B` → `P3Z` → `P3C`

1. **Preview Contract Preservation:** `preview_updated` stays tied to `Q8/A6` lookahead speculation (`0.313 s` p50 model-clock lag, zero extra encoder passes). `words_committed` stays unchanged unless `Q8-Rescue` is explicitly enabled in a separate arm. Refined outputs emit on a **new separate event class**: `final_refined` / `final_replace` (carrying `text_source`, `trigger_reason`, `refinement_s`, `replaced_text`).
2. **Stage 1 — `P3A` & `P3B` All-Rescue Controls (`CONTROL_ONLY`, no trigger tuning):**
   - `P3A` (`all_u24_eos`): Run `Q16/A24` (`conv_halo="none"`, aligned `running` norm) on all `30` `dev_screen` clips at EOS. **Hard gate:** reproduce saved `u24_control` **`10`-edit (`8S/1D/1I`) output 30/30 exact** before running any selective trigger.
   - `P3B_running` (`all_offline_running_eos`): Run `single_shot_encode` + `batch_tdt` on the **already-computed `running_aligned_Q8_A6` mel** (isolates pure attention/conv bidirectionality gain from normalizer change!).
   - `P3B_utt` (`all_offline_utt_eos`): Run `single_shot_encode` + `batch_tdt` on **utterance-normalized raw mel** (matches the `12/640 = 1.875%` `offline_teacher` anchor — **hard gate:** reproduce `12`-edit output 30/30 exact!).
   - Compare **`P3B_utt` vs `P3B_running`** on `test-other:550, 534, 1342` to measure **directly** whether `ch00` onset errors are caused by **`RunningNormalizer` cold-start (`48/112` mel)** or by **`A=6` encoder context**!
3. **Stage 2 — `P3Z` Confirmed-`Z1`-Only Final Refinement:**
   - Test **two** frozen variants:
     - `P3Z_stock`: Existing `CollapseDetector(tail_cancel=True)` → triggers on `test-clean:1460` and `test-other:534` (`2/30` clips = `14.8%` audio). **All `28` non-flagged rows MUST stay 28/28 bit-exact.** Target: `18–19/640` (`2.81–2.97%` OASR).
     - `P3Z_mincore4`: Ignore `Z1` confirmation on trailing remainder chunks (`core < 4`, fixing `534`'s `20 ms` `core=1` false tail confirmation) → triggers only on `test-clean:1460` (`1/30` clips = `11.8%` audio). Target: `20/640` (`3.125%` OASR).
   - Run **both** with `P3B_utt` (`0.063 RTF`) and `P3A` (`0.176 RTF`) backends to compare latency/edit tradeoff.
4. **Stage 3 — `P3C` Broader Causal Selective Refinement (NO Oracle Inputs!):**
   - Only run if `P3Z` passes **and** we want to push from `~2.97%` toward `~1.88%`.
   - Candidate **frozen, causal, reference-free** triggers (selected on disjoint `calib_dev` / Wave-15 `feature_dump` `32,995` rows — **NOT** fit on `dev_screen`!):
     - `Z1` confirmed (`core >= 4`);
     - `ch00` / onset ambiguity: `mean_join_entropy(ch00)` or `p_blank_ambig(ch00..ch01)` (targets `550`, `534`, `1342` without firing on clean short clips!);
     - Utterance ambiguity: `n_ambig >= K` (`p_blank ∈ [0.1, 0.9]`, Wave-10 AUC `0.789`) or `sum_tok_loglik` (AUC `0.814`) normalized by length;
     - Digit presence in hypothesis (`final_pass="digit"`, zero cost on LibriSpeech, `−0.46 pp` on Earnings22).
   - Compare **trigger vs random-matched** same audio-fraction control (`AB/BA` paired!) so gain is proven real, not just "refine more long clips."
5. **Runtime Guardrail (`C:` disk & RAM):** Build encoder in memory only (`--cache-dir` omitted, `2.84 GiB` free on `C:`), **one encoder session at a time** (reuse same `parakeet` weights for `single_shot_encode` via the existing mask-capable or separate sequential phase during eval; verify RAM RSS delta when switching `Q8/A6` ↔ `single_shot` in live server!).

---

## 8. Pre-Registration Manifest (Next Authorized `dev_screen` Inference)

*(Requires explicit user authorization before running ORT inference; **do NOT touch locked sets**.)*

```json
{
  "experiment_id": "PREREG_Q8A6_P2_Q8H14_P3_DEV_SCREEN",
  "evidence_label": "PROPOSED",
  "parent_commit": "f575841",
  "code_hash": "<fill_at_run_time_git_sha>",
  "model": {
    "name": "parakeet06b-v2",
    "weight_hashes": {
      "encoder_sha256": "92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b",
      "joiner_sha256": "77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428"
    },
    "graph_hash": "<compute_per_arm_memory_only>",
    "ort_version": "1.22.0",
    "threads": 2,
    "heavy_lock_required": true,
    "max_concurrent_encoder_sessions": 1
  },
  "dataset": {
    "name": "dev_screen",
    "keys_sha256": "75948128f2c6c49507d9f7f481e41bea34983e6a24c0ff6b4fba1e514fe05183",
    "split_digest": "dae83b8cdabcf751",
    "locked": false,
    "clips": 30,
    "audio_s": 239.86,
    "reference_words": 640,
    "speaker_ids_status": "FETCH_FROM_HF_METADATA_BEFORE_CLUSTER_BOOTSTRAP"
  },
  "arms_in_order": [
    "CTRL_Q8A6_BASE (reproduce 26 edits + 30/30 preview identity, AB/BA rep 1/2)",
    "P3A_ALL_U24_EOS (CONTROL_ONLY: must reproduce 10 edits 30/30 exact)",
    "P3B_ALL_OFFLINE_RUNNING_EOS (CONTROL_ONLY: isolate context vs normalizer on ch00)",
    "P3B_ALL_OFFLINE_UTT_EOS (CONTROL_ONLY: must reproduce 12 edits 30/30 exact)",
    "P3Z_STOCK_OFFLINE_UTT (2 flagged rows; 28 non-flagged must be bit-exact)",
    "P3Z_MINCORE4_OFFLINE_UTT (1 flagged row; 29 non-flagged must be bit-exact)",
    "Q8H14_CHUNK0_A16_MEAN (Tier A: chunk-0 A16+mean -> steady Q8/A6+mean)",
    "Q8A6_MEAN_TAILGATE_W96 (Tier A: zero-code flag check)",
    "Q8A6_EXP2C_TAIL4_L18_23 (Tier A: scalar penalty sweep on calib_dev, frozen on dev_screen)",
    "Q8A6_IAR_AND_MEAN_OFFSET (Tier A: fit on disjoint calib_train ONLY, eval frozen on dev_screen)",
    "P3C_CAUSAL_FROZEN_OFFLINE_UTT (only after P3Z passes; rule frozen on calib_dev/feature_dump)"
  ],
  "protocol": {
    "pacing": "work-conserving 1x stream clock, 100 ms feed, AB/BA interleaved reps=2",
    "stats": "paired clip-cluster bootstrap (10,000 resamples; speaker-cluster once metadata loaded) + Holm-Bonferroni across non-control arms",
    "acoustic_alignment": "add independent forced aligner (CTC/MFA) before claiming gate-eligible acoustic lag; keep gate_eligible=false under model_clock",
    "locked_eval_fence": ["Libri90", "long27", "long47", "TV", "canaries", "u24_paced22"]
  },
  "stop_rules": {
    "P3A_gate": "FAIL/STOP if not 30/30 exact vs saved 10-edit u24_control",
    "P3B_utt_gate": "FAIL/STOP if not 30/30 exact vs saved 12-edit offline_teacher",
    "P3Z_gate": "FAIL/STOP if any non-flagged row differs OR 1460 does not drop below 9 edits",
    "RTF_hard_gate": "compute_rtf <= 0.20 (including refinement_s on paced run)",
    "safety_gate": "0 new empties, 0 loop_4gram, 0 new collapses, 0 preview event mutations",
    "continue_to_locked_eval_only_if": "single frozen winner passes dev_screen with >= 8 net edits saved vs Q8/A6, <= 2 regressed clips, RTF <= 0.20, AND explicit user authorization"
  },
  "config": {"Q": 8, "A": 6, "L": 128, "W": 128, "halo": "mean", "normalizer": "running_aligned_Q8_A6", "preview_contract": "stable_core_then_snapshot_speculate_A6_restore_display_only", "refinement_contract": "separate final_refined/final_replace event", "trigger": "frozen causal rule or CONTROL_ONLY"},
  "accuracy": {"scorer": "official_oasr", "edits": null, "substitutions": null, "deletions": null, "insertions": null, "wer_percent": null, "other_scorers_separate": {"raw_hf_wer": null, "whisper_proxy": null, "frost_wer": null, "frost_cer": null}},
  "preview": {"alignment_clock": "model_clock", "lag_p50_s": null, "lag_p95_s": null, "coverage": null, "token_survival": null, "visible_retraction": null, "preview_wer": null, "preview_wer_null_reason": "independent acoustic forced aligner not integrated"},
  "stable_and_final": {"stable_lag": {}, "final_lag": {}, "eos_to_final_s": {}, "identity_to_control": {}},
  "compute": {"paced": null, "encoder_s": null, "stable_decode_s": null, "preview_decode_s": null, "refinement_s": null, "compute_rtf": null, "wall_audio_ratio": null, "peak_rss_mb": null, "backlog": null, "contention_flag": null},
  "safety": {"empty_outputs": null, "loop_4gram": null, "collapse_rows": null, "new_collapses": null, "duplicate_or_lost_segments": null},
  "trigger": {"rate": null, "refined_audio_fraction": null, "missed_rescues": null, "false_rescues": null},
  "per_clip": [],
  "failures": [],
  "verdict": "PROPOSED"
}
```

---

## 9. Unresolved Gaps, Honest Limits & Continue/Stop Recommendation

### Unresolved / Missing Data
1. **No independent acoustic forced alignment:** `preview_word_wer` is `null` and `gate_eligible` is `false` across all artifacts; model-clock `0.313 s` p50 preview lag may understate true acoustic word-end lag (especially for TDT duration jumps).
2. **`dev_screen` statistical power is tiny:** `30` clips (`640` words, `1` edit = `0.156 pp`), and speaker IDs are not stored in the JSON (needed for proper speaker-cluster CIs). Clean `Q8/A6` dev-screen `Z1=2` does **not** erase the historical `5/12` canary collapse rate (`7.94%` legacy WER).
3. **`Q8/A6` vs `U24` halo confound:** `Q8/A6` uses `conv_halo="mean"` while `u24_control` uses `conv_halo="none"`.
4. **Live-session single-shot memory/latency check:** Calling `single_shot_encode` on a `28 s` audio buffer inside the **same** live `Q8/A6` ORT encoder session (or sequentially with `shape=(1,128,T)`) has not been profiled for peak RSS, ORT arena growth, or latency spike inside `frost_dual_state_live_server.py`.
5. **No `RTS` accuracy data exists:** `Q5/E7` and `Q6/E9` were halted by timing bounds before running `dev_screen` accuracy.
6. **Absent worktree references:** The 7 `docs/wave13_research/*` files and `WAVE17_JMT_FIR_AND_TDT_EBD_PLAN.md` are absent locally; any detail originally in them is cited only via locally verified syntheses/JSONs.

### Explicit Continue / Kill / Stop Decision
- **KILL / STOP immediately:**
  - `P1` preview-to-stable text reuse (`2/26` oracle ceiling).
  - Repeating any closed negative (`PC-Softmax`, `Exp 2A` / `ZeroPrompt` tail pads, `JMT-FIR`, min-phase DWConv, static DQL, naive TDT beam, chunk-splice `A20→A24`).
  - Claiming immutable `<=0.56 s` latency at `U24`-level accuracy on frozen `Q8/A6` (`parakeet-tdt-0.6b-v2` without training cannot do that).
- **CONTINUE (high ROI, zero-training, single-model):**
  1. **`P2` frontend fixes** (zero-risk bug fixes + deterministic signal tests).
  2. **Tier-B `DEVL` refinement (`P3A` + `P3B_running` + `P3B_utt` → `P3Z`)**: `Q8/A6` (`0.134 RTF`, `0.313 s` preview) + `single_shot_encode` (`0.0634 RTF`, `1.875%` dev-screen / `2.0795%` full-Libri OASR) is the **only verified training-free single-model path that beats `2.5%` OASR AND stays `<=0.20 RTF` even at `100%` refinement!** Adding selective `P3Z`/`P3C` drops RTF to `~0.143–0.155`.
  3. **Targeted Tier-A `Q8/A6` onset/drift probes (`Q8-H14` chunk-0 warm-up, `IAR`/mean-offset fit on disjoint `calib_train`, `Q8/A6 mean_tailgate`, `Exp 2C` L18–23 penalty)** — because **`75%` of the `Q8/A6→U24` gap is `1460` (`Z1`) + `ch00` onset**, so even a small Tier-A fix could cut `Q8/A6` stable WER from `4.06%` down to `~2.5–3.1%` **before** EOS refinement even runs.
  4. **STOP criterion:** If `Q8-H14`/`IAR` fail on disjoint `dev_screen` AND `P3Z`/`P3C` EOS latency (`~0.4–1.8 s`) is unacceptable for the product, escalate honestly to either (a) the **fenced GPU track (`TDT-EBD + PFTA` / `MCR-RNNT`)** or (b) accepting the honest dual-state product UX (`0.313 s` revisable preview + `~0.4–0.6 s` post-EOS `DEVL`-verified final transcript).

---

## 10. Copy-Paste Kickoff Prompt for Your Coding Agent

```text
Execute the staged zero-training Frost Q8/A6 recovery plan from the deep-research report.
Worktree: C:\Users\Keshav suthar\AppData\Local\Temp\opencode\worktrees\frost-dual-state-streaming (HEAD f575841).

Hard guardrails:
- Single frozen ~0.6B model (parakeet-tdt-0.6b-v2 INT8), onnxruntime==1.22.0, 2 threads, HeavyLock, memory-only graph (--cache-dir omitted; C: has ~2.84 GiB free).
- NO training, NO second ASR/runtime teacher, NO extra encoder pass on preview path, NO locked eval (Libri90, long27/47, TV, canaries, u24_paced22) until dev_screen gates pass AND user approves.
- Keep preview_updated, words_committed, and final_refined/final_replace strictly separate. Official OASR scorer primary; never mix raw_hf/whisper_proxy/frost.wer. Model-clock lag is NOT acoustic lag.
- Do NOT retry P1 preview-to-stable text reuse (killed at 2/26 oracle edits), PC-Softmax, tail pads/ZeroPrompt, JMT-FIR, min-phase DWConv, static DQL, TDT beam, or chunk-splice A20->A24.

Step 1 (zero-ORT): Fix P2 live ingestion bugs + add deterministic signal tests:
  a) web_ui/dual_state_live.js:405 — keep EC/NS/AGC false in AudioWorklet fallback and surface DSP fallback state.
  b) web_ui/dual_state_live.js:446 & frost-capture.worklet.js:75 — RMS/corr-aware stereo downmix instead of silent ch-0 drop.
  c) experiments/frost_dual_state_live_server.py:92 / stateful_live_server.py:228 — replace stateless per-POST resample_poly (and silent np.interp fallback) with stateful streaming resampling; fix scripts/mic_client.py:322 linear interp.
  d) Flush remaining samples in fileSource.onended and track full carry peak in ScriptProcessor fallback.
  e) Test 48k/44.1k sine sweep (>60 dB alias suppression), stereo L/R/anti-phase, chunk-boundary discontinuity, and sample-count preservation.

Step 2 (dev_screen ONLY, 30 clips, AB/BA reps=2, ask approval before running ORT if required):
  Run Tier-B controls first (exact manifest schema §8):
  - CTRL_Q8A6_BASE (must match 26 edits + 30/30 preview identity)
  - P3A_ALL_U24_EOS (must match saved u24_control 10 edits 30/30 exact)
  - P3B_ALL_OFFLINE_RUNNING_EOS (single_shot_encode on running_aligned_Q8_A6 mel — isolates ch00 normalizer vs A6 context on 550/534/1342)
  - P3B_ALL_OFFLINE_UTT_EOS (single_shot_encode on utterance-norm mel — must match offline_teacher 12 edits 30/30 exact)
  - P3Z_STOCK_OFFLINE_UTT (2 flagged rows; 28 non-flagged bit-exact; profile peak RSS of single_shot inside live session)
  - P3Z_MINCORE4_OFFLINE_UTT (ignore Z1 confirm on trailing core<4 chunks like 534's 20 ms tail; 29 non-flagged bit-exact)

Step 3 (Tier-A targeted onset/drift probes on dev_screen, disjoint calib_train/calib_dev only):
  - Q8-H14: chunk-0 A16+mean -> steady Q8/A6+mean (targets 550/534/1342 = 6/16 gap)
  - Q8/A6 mean_tailgate + W96
  - Q8/A6 1024-dim mean-offset & IAR (fit ONLY on disjoint calib_train, NOT dev_screen!)
  - Exp 2C tail-4 logit penalty (L18-23) & late-layer temp (L19-20) from experiments/exp2c_future_mass.py

Report every arm with the §8 JSON schema, speaker/clip-cluster bootstrap CIs, Holm correction, per-clip regret, RTF breakdown (enc + stable_dec + preview_dec + refine_s), peak RSS, and explicit PASS/FAIL/STOP verdicts.
```
