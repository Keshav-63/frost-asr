# Wave-10 P1 — Latency Protocols: Burst-Aligned Lookahead Ramp, A32 Free-Burst Test, Selective A20→A24 Escalation

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Date:** 2026-12-19 · **Temp-only, no repo edits** · Directory: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave10_sel\`

Model/harness: frozen Parakeet-TDT-0.6B-v2 int8 stateful streaming, Q=16, L=128, W=128, `chunk_full`, utterance-normalized mel, incremental greedy TDT, one in-memory ORT encoder session at a time, threads=2, shared `heavy_eval.lock` (5 s poll, 20 s heartbeat, stale 15 min).
Working-tree note: `frost/stream/stateful_encoder.py` had uncommitted integration edits during this run; its new `DEFAULT_GRAPH_OPTS` (`linpos_pt`/`pre_nomask`) failed at session build (`InvalidGraph` in the linear_pos prefix session), so all runs explicitly used the wave-9 verified exact graph `graph_opts=('linpos_cache','dw_exact','nomask')` with `use_iobinding=False` for comparability with `latency_sweep`.
**Driver validation:** fresh U24 and A20 runs reproduce `latency_sweep/libri90_results.json` **90/90 exact hypothesis, 90/90 exact raw pieces, 90/90 exact token frames**.

---

## 1. TL;DR verdicts

| Experiment | Verdict |
|---|---|
| **Burst-aligned ramp** `[chunk0 A=16 (E=32=2 bursts) → steady A=24]` | **Latency win confirmed, robustness FAIL.** First-token p50 burst **4.04 → 2.77 s (−1.27 s)**, continuous **3.39 → 2.76 s (−0.63 s)**; work ratio **0.965**; Libri90 WER 2.54/3.46% (clean better than U24 2.63%, other +0.33 pp, exact 63/90). **But 2 NEW long-clip collapses on known-7** (`known:1008` 72.1% WER, `known:1533` 91.7% WER; plus `known:1455` still collapsed → 3/7 known-7 collapses vs U24 1/7). **Not recommended as specified.** |
| **A32 steady** (E=48=3 bursts, same burst wait as A=24) | **Safe on long-27, not a free accuracy win.** 0 new collapses on 27 long clips; **rescues `known:1455`** (2.0% vs 63.3%; known-7 collapses 0/7 vs U24 1/7); `test-clean_long:1790` still collapses (as under U24). Libri90: clean WER 2.63% (=U24, CER +0.20 pp), **other 2.96% vs 3.13% (−0.17 pp)**, overall 2.75% vs 2.80%, exact 71/90; TV 3.66% and Monsoon6 6.38% unchanged vs U24. Burst first-token 4.13 vs 4.04 s and burst lag p50/p95 3.27/4.06 vs 3.15/3.92 s (same burst count; +compute), **continuous lag +0.68/+0.78 s** (intrinsic window lag +0.56/+0.64 s); **work ratio 1.140** (+14%). Optional burst-latency/robustness operating point, not a default accuracy upgrade. |
| **Selective A20→A24 chunk router** (causal online features, budget r≤10–15%) | **Honest negative for chunk-level router at r≤15%, confirmed by real gated runs.** A20↔U24 piece-diff chunks 50/536 = **9.3%** Libri90 (37/341 = 10.9% long27). Best causal online features are weak (univariate AUC 0.60–0.65 on Libri90, consistent direction on long27/TV; logistic regression 10-fold grouped CV AUC **0.61**, full-fit 0.70). Offline splice at r=10.1–14.9%: precision **0.22–0.28**, recall **0.24–0.38**; WER **2.80–2.89 / 3.95%** vs A20 2.89/3.95 and U24 2.63/3.13. **Actual gated runs** (A20 default + encoder/TDT snapshot-rollback retry at A24): `rule_top_r10` (r=9.5%, work **1.018**) → Libri90 **2.81/3.62%**, exact 75/90, long27 WER 6.60% with **1 NEW collapse `test-other_long:354`** (cascade-induced, retried chunk 5 then blank stall) and 1790 rescued, TV 3.66%; `logreg_best_r12` (r=12.5%, work **1.073**) → Libri90 **2.81/5.11%** (other WER degrades via cascade on `test-other:2037`, 17 word edits), exact 75/90, long27 WER 4.95% no new collapses (1790 rescued), TV retry 27%/work 1.22. Neither reaches U24 WER parity; gated actual differs from offline splice on 13/90 utts and only 41/51 (rule) / 53/67 (logreg) retried chunks match full-U24 pieces. Oracle piece-diff retry (r=9.3%) gives exactly U24 (2.63/3.13, 90/90). **Utterance-level escalation** (`n_ambig ≥ 4`, finish-time re-run signal) has a much stronger causal signal (AUC 0.79) and reaches 2.80/3.29% at 16% flagged utts (work 1.205) offline, but reverts long27 to 6.77% — promising follow-up, not validated. |

---

## 2. Protocol summary table (fresh same-session measurements)

`WER clean/other` = LibriSpeech 60 test-clean / 30 test-other (stride subset); `exact/90` = exact hypothesis match vs U24; `collapses` = offline collapse rule (≥2 trailing speech-active zero-token chunks, or Z_K2 pair after ≥3 tokens, or WER≥30% with whole WER<20% / ≥50%) on long-27 (known-7 + 20 out-of-set long clips); `retry/work` = retried chunk fraction / encoder-frame work ratio vs U24; first-token and lag are paced realtime simulations (burst = 1.28 s blocks of 128 mel; continuous = 1× arrival) from measured per-chunk wall times.

| Protocol | WER clean/other | CER clean/other | exact/90 | long-27 collapses (new) | retry / work | first-token p50 burst / cont (s) | lag p50/p95 burst; cont (s) | enc RTF; chunk mean/p95 ms | notes |
|---|---|---|---|---:|---|---:|---|---|---|
| **U24** baseline | 2.63 / 3.13% | 1.09 / 1.08% | 90/90 | 2/27: `1455`, `1790` (0 new) | 0 / **1.000** | 4.04 / 3.39 | 3.15/3.92 ; 2.46/3.26 | 0.165 ; 193/292 | Q16 A24, L=W=128; window lag p50/p95 2.25/3.05 s |
| **A20** uniform | 2.89 / 3.95% | 1.20 / 1.74% | 72/90 (10 word edits) | 1/27: `1455`; rescues `1790` (0 new) | 0 / **0.924** | 4.09 / 3.12 | 3.21/4.00 ; 2.26/3.03 | 0.214* ; 250/448 | A=20 all chunks; window lag 1.99/2.73 s; TV 2.44%*, Monsoon6 6.38% |
| **RAMP** chunk0 A=16→A=24 | **2.54 / 3.46%** | **0.71 / 1.25%** | 63/90 (16 word edits) | **3/27**: `1008`, `1455`, `1533` → **NEW: `1008`, `1533`**; rescues `1790` | 0 / **0.965** | **2.77 / 2.76** | 3.07/4.07 ; 2.42/3.40 | 0.224* ; 262/626* | E0=32=2 bursts then A24; window lag 2.09/3.05 s; TV 2.44%, Monsoon6 7.45% |
| **A32** steady | 2.63 / **2.96%** | 1.29 / 0.98% | 71/90 (7 word edits) | 1/27: `1790`; **rescues `1455`** (0 new) | 0 / **1.140** | 4.13 / 4.12 | 3.27/4.06 ; 3.14/4.04 | 0.241* ; 282/413 | E=48=3 bursts (same wait as A24); window lag 2.81/3.69 s; TV 3.66%, Monsoon6 6.38% |
| **Gated `rule_top_r10`** (A20 default → A24 retry if `st_top_margin_min ≤ 0.2857`) | 2.81 / 3.62% | 1.15 / 1.54% | 75/90 (8 word edits; 81/90 vs A20) | **2/27**: `1455`, **`354` NEW**; rescues `1790` | **9.5% / 1.018** | 4.04 / 3.08 | 3.25/**4.28** ; 2.30/3.35 | 0.248* ; 290/792* | real gated run (51 retries); long27 WER 6.60%; TV 3.66%*, Monsoon6 6.38%; offline splice→actual 13/90 utts differ |
| **Gated `logreg_best_r12`** (A20 default → A24 retry if 15-feature LR ≥ 0.5669) | 2.81 / **5.11%** | 1.18 / 2.72% | 75/90 (17 word edits; 81/90 vs A20) | 1/27: `1455`; rescues `1790` (0 new) | **12.5% / 1.073** | 4.03 / 3.07 | 3.15/3.94 ; 2.22/2.99 | 0.181* ; 211/498* | real gated run (67 retries); long27 WER 4.95%; TV 3.66%* (retry 27.3%, work 1.22 on TV+M6), Monsoon6 6.38%; cascade degrades `test-other:2037` to 56% WER |

\* Host load varied across the sequential protocol passes (shared 2-core/4-thread box, many queued agents); enc_rtf/chunk-ms are not a clean A/B (A20 has 10% fewer frames than U24 yet ran slower). Intrinsic window lag is load-independent; burst first-token and A32/A24 geometry are structural. Long-27 overall WER (dominated by collapsed clips): U24 6.94%, A20 4.51%, RAMP 7.46%, A32 4.08%; **non-collapsed** long-27 clips only: 2.61 / 2.27 / 2.22 / 2.32% (25/26/24/26 clips).

### 2.1 Part 1 detail — burst-aligned ramp

- Geometry: chunk 0 window E=Q+A=32 frames = 256 mel = **exactly 2 bursts** (ready 2.56 s); U24 chunk 0 E=40=320 mel needs the 3rd burst (3.84 s). Chunks ≥1 use A=24: 56, 72, …, 168 frames → same 1.28 s burst grid as U24, so only chunk 0 moves earlier.
- Measured first-token p50: burst **2.77 s** (vs 4.04 U24, −1.27 s; p95 3.10 vs 4.15) and continuous **2.76 s** (vs 3.39, −0.63 s; p95 3.05 vs 3.51). Work ratio 0.965 (chunk 0 E=32 saves ~6.6 frames/utt average incl. short clips).
- Libri90: clean WER 2.54%/CER 0.71% (U24 2.63/1.09), other 3.46%/1.25% (U24 3.13/1.08), overall 2.86%/0.89% (U24 2.80/1.09); exact 63/90, 16 word edits. TV 2.44% (better than U24 3.66%), Monsoon6 7.45% (worse than U24 6.38%, one word).
- **Long-clip collapse failure:** `known:1008` chunk token counts U24 `[6,7,8,2,5,4,8,10,6,4,6,3]` → RAMP `[6,7,8,2,0,0,0,0,0,0,0,0]` (WER 72.1%, 8 trailing speech-active zero chunks); `known:1533` U24 `[4,5,9,7,8,3,5,5,0]` → RAMP `[5,0,0,0,0,0,0,0,0]` (WER 91.7%). The chunk-0 A=16 forward pass changes hidden/KV state (and token count for 1533) and cascades into a blank stall later, even though steady chunks are identical to A24. `known:1455` stays collapsed (but WER improves 63.3→20.4% under RAMP); `test-clean_long:1790` is rescued (0.0%).
- Verdict: ramp delivers the predicted −1.28 s burst / −0.64 s continuous first-token gain at slightly *less* compute, but **must not be enabled as-is** because it introduces two new known-7 collapses (same fragile clips `known:1008`, `known:1533` that broke A22/Q8_A24). Possible safe variants not tested here: gate chunk-0 A16 on non-fragile onset conditions, or keep chunk 0 at A=20/24 and only align later chunks (no first-token gain), or couple with collapse rescue/fallback.

### 2.2 Part 1 detail — A32 steady ("free" in burst latency)

- Same burst wait as U24/A24: chunk 0 E=48=384 mel = 3 bursts; chunk k window end 128(k+3) mel = burst k+3, identical to U24's ceil((128k+320)/128). Burst first-token 4.13 vs 4.04 s (+0.09 s compute only), burst lag p50/p95 3.27/4.06 vs 3.15/3.92 s (slightly higher per-chunk wall).
- Cost: work ratio **1.140** (full chunks E=48 vs 40 = +20%, tails unchanged); continuous latency pays the full +0.64 s lookahead (window lag 2.81/3.69 vs 2.25/3.05 s; paced continuous lag 3.14/4.04 vs 2.46/3.26 s; continuous first-token 4.12 vs 3.39 s).
- Accuracy: TV 3.66% / CER 1.00 (identical to U24), Monsoon6 6.38% / CER 2.64 (WER equal; CER 2.43→2.64), Libri90 clean WER equal 2.63% (CER 1.29 vs 1.09), other WER **2.96 vs 3.13%** (CER 0.98 vs 1.08), overall WER 2.75 vs 2.80%, exact 71/90, 7 word edits vs U24.
- **Long-27 (cautious check):** no new collapses; `test-clean_long:1790` still collapses exactly as under U24 (65.6%, 32 tokens, chunks `[7,7,8,8,2,0,0,…]`); **`known:1455` is rescued** (2.0% WER, 108 tokens, 0 collapse flags vs U24 63.3%). Known-7 collapses: **0/7** (U24 1/7). Out-of-set 20: 1/20 (`1790`, same as U24). Non-collapsed long-27 WER 2.32% (U24 2.61%, A20 2.27%).
- Verdict: A32 is the only tested protocol that combines **no new collapses on 27 long clips + rescue of `known:1455`** with unchanged TV/Monsoon and slightly better Libri90 "other" WER; it costs +14% encoder frames and +0.64 s continuous lag, while being burst-latency-free (same 3-burst wait, burst first-token ≈ U24). Reasonable optional operating point for burst/file use or as a long-clip robustness lever; not a clean latency win.

### 2.3 Part 2 detail — selective A20→A24 escalation

**Chunk disagreement (fresh A20 vs U24, Q=16 grid):**

| Set | chunks | piece-diff chunks | ntok-diff | frame-diff | utts any piece-diff | whole-hyp diff | chunk0 diff | mid diff | last diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Libri90 | 536 | **50 (9.33%)** | 45 | 177 | 25/90 | 18/90 | 5/90 | 41/356 | 4/90 |
| long-27 | 341 | 37 (10.85%) | 33 | 116 | 16/27 | 12/27 | 0/27 | 33/287 | 4/27 |
| TV+Monsoon6 | 66 | 9 (13.64%) | 7 | 24 | 3/7 | 1/7 | 1/7 | 8/52 | 0/7 |

Diffs are mostly word-boundary/token-split flips at chunk boundaries (often adjacent chunk pairs), not acoustic word errors; A20 has 10 word edits in 8/90 Libri90 utts vs U24.

**Online features (causal, from the just-decoded A20 chunk + prior chunks only) — top univariate AUCs for piece-diff:**

| Feature (A20 chunk) | Libri90 AUC | long-27 AUC | TV+M6 AUC | direction |
|---|---:|---:|---:|---|
| `st_top_margin_min` (min joiner top1–top2 logit margin) | **0.355** | 0.305 | 0.240 | lower margin → diff |
| `st_top_margin_p10` | 0.385 | 0.350 | 0.253 | lower → diff |
| `st_top_margin_mean` | 0.387 | 0.351 | 0.248 | lower → diff |
| `st_p_blank_blank_mean` | 0.358 | 0.235 | 0.160 | lower p(blank) on blank joins → diff |
| `st_pb_frac_ambig_10_90` (frac joins p_blank∈[0.1,0.9]) | **0.610** | 0.692 | **0.812** | higher → diff |
| `st_ent_max` / `st_ent_mean` (joiner entropy) | 0.607 / 0.600 | 0.671 / 0.659 | 0.801 / 0.823 | higher → diff |
| `st_tok_loglik_sum` / `st_tok_p_mean` | 0.418 / 0.429 | — | — | lower token confidence → diff |
| `frame_norm_std`, `ntok`, `chunk_idx`, `chunk0`, `short_tail` | ~0.50–0.55 | weak | weak | structural features near chance |

Signal direction replicates on long-27 and TV/Monsoon, but separation is weak (AUC ~0.60–0.65 Libri90 for joiner-confidence features). Step/energy/duration/first-token-position features were near chance.

**Fixed policies (offline chunk splice: flagged chunk → U24 chunk pieces, else A20 pieces; exact = exact hyp vs U24):**

| Policy | retry r | work ratio | precision / recall | WER clean/other | CER clean/other | exact/90 | long-27 spliced WER (r) |
|---|---:|---:|---|---:|---:|---:|---|
| A20 none (`=A20`) | 0.0% | 0.924 | — | 2.89 / 3.95% | 1.20 / 1.74% | 72/90 | 4.51% |
| U24 all (`=U24`) | 100% | 1.924 | 0.093 / 1.00 | 2.63 / 3.13% | 1.09 / 1.08% | 90/90 | 6.94% |
| **Oracle piece-diff** | **9.3%** | 1.024 | 1.00 / 1.00 | **2.63 / 3.13%** | 1.09 / 1.08% | **90/90** | 6.94% |
| chunk0 only | 16.8% | 1.126 | 0.056 / 0.10 | 2.89 / 3.95% | 1.24 / 1.77% | 74/90 | 4.51% (7.9%) |
| tail chunks only | 36.8% | 1.130 | 0.061 / 0.24 | 3.24 / 3.95% | 1.31 / 1.74% | 71/90 | 5.21% (17.0%) |
| chunk0 or tail | 50.7% | 1.306 | 0.063 / 0.34 | 3.24 / 3.95% | 1.36 / 1.77% | 73/90 | 5.21% (24.9%) |

Pre-emptive chunk0 or tail retiming is worthless (chunk0 diff 5/90; tail diff 4/90); chunk0-only even worsens CER. (Tail chunks are 37% of Libri90 chunks because every utterance ends with ~2–3 truncated-lookahead chunks.)

**Causal chunk-level routers at r≈10–15% (threshold rules on single features, and L2 logistic regression on 9/19/16-feature sets; 10-fold CV grouped by utterance):**

| Router (selected for gated run) | rule | retry r Lib | work | precision / recall (Lib) | WER clean/other | CER clean/other | exact/90 | long-27 spliced WER (r) | TV / Monsoon6 spliced |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| `rule_top_r10` | `st_top_margin_min ≤ 0.2857` | 10.1% | 1.024 | 0.28 / 0.30 | 2.89 / 3.95% | 1.16 / 1.64% | 78/90 | 5.56% (9.1%) | 4.88 / 6.38% |
| `rule_top_r15` | `st_top_margin_min ≤ 0.3977` | 14.9% | 1.073 | 0.24 / 0.38 | 2.89 / 3.95% | 1.16 / 1.64% | 80/90 | 5.64% (10.3%) | 4.88 / 6.38% |
| `logreg_best_r12` | 15-feature LR ≥ 0.5669 (CV AUC **0.612**, full-fit 0.701) | 11.9% | 1.066 | 0.23 / 0.30 | 2.80 / 3.95% | 1.16 / 1.54% | 76/90 | 5.21% (10.6%) | 3.66 / 6.38% |

Best single-feature rules per budget (Libri90; Libri90 clean/other WER, exact): r=5% `st_tok_loglik_sum ≤ −0.96`: 2.80/3.95, 74/90 (P 0.30, R 0.16); r=8% `st_top_margin_min ≤ 0.219`: 2.89/3.95, 77/90 (P 0.33, R 0.28); r=10% `st_top_margin_mean ≤ 5.73`: 2.80/3.79, 76/90 (P 0.22, R 0.24); r=12% `st_top_margin_p10 ≤ 1.78`: 2.80/3.95, 78/90 (P 0.27, R 0.34); r=15% `st_top_margin_p10 ≤ 2.03`: 2.80/3.95, 79/90 (P 0.23, R 0.36); r=20% `st_top_margin_min ≤ 0.637`: 2.80/3.95, 83/90 (P 0.21, R 0.44). Logistic regression CV AUC by feature set: small 0.595, core 0.595, all16 **0.612**; CV precision/recall at 10%: 0.19/0.20 (all16, l2=10, balanced), at 15%: 0.17/0.28. **No chunk-level causal router reaches A20/A24 parity at r≤15%:** best Libri90 gain is −0.09 pp clean WER only (other unchanged at 3.95%), exact improves from 72→78–80/90 but WER barely moves because caught diffs are mostly benign token-split pairs; long-27 spliced WER is 5.2–5.6% (worse than A20 4.51%) because retrying chunks of `test-clean_long:1790` with U24 encoder output reverts A20's rescue.

**Utterance-level escalation (offline splice; default A20 streaming for all, at finish re-run whole utterance at A24 if a causal utterance-level feature flags it):**

| Utterance rule | Libri90 flag rate | work ratio | WER clean/other | exact/90 | long-27 flag rate / WER |
|---|---:|---:|---:|---:|---|
| `n_ambig ≥ 4` (chunks with any joiner p_blank∈[0.1,0.9]) | 15.6% | 1.205 | 2.80 / 3.29% | 80/90 | 66.7% / 6.77% |
| `n_ambig ≥ 3` | 41.1% | 1.512 | 2.72 / 3.29% | 86/90 | 92.6% / 6.94% |
| all utterances | 100% | 1.924 | 2.63 / 3.13% | 90/90 | 100% / 6.94% |

Utterance-level features are much stronger than chunk-level: `n_ambig` AUC 0.789, `sum_tok_loglik` 0.814 (inverse), `sum_ambig_frac` 0.728. Flagging ~16% of utterances (longest/most ambiguous) improves Libri90 clean WER 2.89→2.80 and other 3.95→3.29 (exact 72→80/90) at work 1.205, but flags 67% of long-27 clips (reverts 1790 rescue to U24-like collapse, long WER 6.77%). This is an offline-splice estimate only (finish-time whole-utterance A24 re-run); not integration-validated and not recommended before a real gated test and a long-clip safety gate.

### 2.4 Gated actual run (A20 default + encoder/TDT snapshot-rollback retry at A24)

Both selected routers ran for real on Libri90 + long-27 + TV/Monsoon6: every chunk runs at A=20; before each chunk the encoder state (conv/KV/mel buffers) and incremental TDT state (predictor output, LSTM states, `tf`, `next_frame`, pieces/trace lengths) are snapshotted; if the causal router fires on the just-decoded A20 chunk, the encoder is restored to the pre-chunk snapshot and the chunk is re-run at A=24 (extra 4 lookahead frames), the TDT is rolled back and re-decoded on the A24 frames, and the A24 tokens + encoder state are committed. Retry wall time is measured separately for pacing (continuous retries wait +0.32 s for the A24 window plus retry compute; burst retries share the same 3-burst grid and only add compute). Total gated run 683.5 s under lock.

| Gated router (actual) | retry r Lib / work | Libri90 WER clean/other (CER) | exact/90 vs U24 (vs A20); word edits vs U24 | long-27 collapses (new) / WER | long-27 retry / work | first-token p50 burst/cont | lag p50/p95 burst; cont | TV / Monsoon6 WER (retry) | splice↔actual hyp diffs; retried chunks = full U24 pieces |
|---|---|---:|---|---|---|---:|---|---|---|
| **`rule_top_r10`** | 9.5% / **1.018** | **2.81 / 3.62%** (1.15 / 1.54) | 75/90 (81/90); 8 | **2/27: `1455`, `354` NEW**; rescues `1790`; WER 6.60% | 9.1% / 1.002 | 4.04 / 3.08 | 3.25/4.28 ; 2.30/3.35 | 3.66% (6.1%) / 6.38% | **13/90** utts differ; **41/51** (10 differ) |
| **`logreg_best_r12`** | 12.5% / **1.073** | **2.81 / 5.11%** (1.18 / 2.72) | 75/90 (81/90); 17 | 1/27: `1455`; rescues `1790` (0 new); WER 4.95% | 11.4% / 1.028 | 4.03 / 3.07 | 3.15/3.94 ; 2.22/2.99 | 3.66% (27.3%) / 6.38% | **13/90** utts differ; **53/67** (14 differ) |

Observations from the real gated runs:
- **Cascade/state effects are material:** 13/90 Libri90 hypotheses differ from the offline chunk-piece splice for both routers; only 80% (rule) / 79% (logreg) of retried chunks match the full-U24 streaming chunk pieces (because prior retried chunks altered the encoder/TDT state), and 8/485 (rule) / 6/469 (logreg) non-retried chunks no longer match the pure A20 run. The offline splice underestimates the unpredictability of gating on the A20 state.
- **`rule_top_r10` new collapse `test-other_long:354`:** U24 chunk tokens `[7,7,8,10,7,1,9,9,10,9,3]` (WER 10.0%), A20 `[7,7,8,10,7,0,9,9,10,9,2]` (WER 5.0%) — neither collapses. Gated rule retries chunk 5 (the low-margin chunk; A20 had 0 tokens there, full U24 had 1) and after rollback+A24 decode chunk 5 emits 1 token then chunks 6–10 emit zero tokens → trailing speech-active zero run 5 + Z_K2 + WER 52.5% collapse. `logreg_best_r12` did not retry chunk 5 on this clip and left it uncollapsed (WER 5.0%). Both gated runs preserve A20's rescue of `test-clean_long:1790` and keep `known:1455` collapsed (same as A20/U24).
- **`logreg_best_r12` other-WER degradation:** `test-other:2037` has A20 WER 18.8% (`Perhaps a relation who might suit us and be glad of our place.`, missing "she may have"), U24 0.0%; the gated run retried 2/5 chunks and its cascade produced `Perhaps and be glad of our place.` WER 56.2%, pushing Libri90 other WER to 5.11% (17 word edits vs U24, 11 vs A20) and even *raising* CER other to 2.72%. `rule_top_r10` improved over offline splice on Libri90 (2.81/3.62 vs splice 2.89/3.95) but its other WER still exceeds U24's 3.13% and TV reverts to U24-level 3.66% (A20 had 2.44%).
- Pacing: retries did not change first-token p50 (mid-utterance chunks), but burst-lag p95 worsened for `rule_top_r10` (4.28 vs A20 4.00 / U24 3.92 s) because its retries hit a few late/long chunks under host contention; continuous lag p50 sits between A20 and U24 (2.30 / 2.22 s) with p95 ~3.35 / 2.99 s. `enc_rtf` values (0.248 vs 0.181) reflect host-load noise across the two router passes; use work ratio for compute cost.
- **Verdict:** neither real gated router reaches U24 WER parity (other 3.62% or 5.11% vs 3.13%) at r=9.5–12.5%; the simple rule even creates one new long-27 collapse via state mismatch. Chunk-level selective A20→A24 escalation is an honest negative as specified; if revisited, it needs a stronger trigger plus cascade-safe validation (e.g., finish-time full-utterance A24 re-run instead of mid-stream chunk splicing, or TDT re-decode from a longer anchor) and explicit long-clip collapse checks.

---

## 3. Recommendations

1. **Do not ship the `[chunk0 A=16 → A24]` ramp as-is.** It meets the latency target (burst first-token 2.77 s, −1.27 s) at work 0.965 and slightly better clean CER, but causes 2 new known-7 collapses (`known:1008`, `known:1533`). If the −1.28 s burst first-token is important, investigate a guarded ramp (e.g., chunk0 A=16 only when onset is robust / leading silence, or fallback/Z1 alert + rescue) with the known-7 collapse checks as a hard gate.
2. **A32 steady is a defensible optional mode for burst-grid / long-clip robustness:** same burst wait as A24, 0 new collapses on 27 long clips, rescues `known:1455`, TV/Monsoon unchanged, Libri90 other WER −0.17 pp, at +14% encoder frames and +0.64 s continuous lag (burst latency unchanged). Keep U24 as the accuracy/latency default unless the `known:1455` rescue or other-WER gain matters and continuous latency is acceptable. (Small-n: TV 1 clip, Monsoon6 94 words, 27 long clips.)
3. **Chunk-level selective A20→A24 escalation is not worth integrating at r≤10–15%:** joiner-confidence features have only weak causal separation of the ~9% piece-diff chunks (CV AUC 0.61; precision 0.22–0.28 at r=10–15%), actual gated runs give 2.81/3.62% (rule, work 1.018) or 2.81/5.11% (logreg, work 1.073), and retries cause cascade/state effects (13/90 utts differ from offline splice; rule introduces a new long-27 collapse `test-other_long:354`; logreg degrades `test-other:2037` to 56% WER). The oracle bound shows headroom is real only with a much better trigger (oracle r=9.3% = U24 exactly) and a cascade-safe retry mechanism.
4. **Follow-up with genuine promise:** utterance-level escalation using aggregate joiner ambiguity (`n_ambig`, `sum_tok_loglik`) has AUC 0.79 vs chunk-level 0.61; a real gated whole-utterance A24 re-run (finish-time, work 1.2×) could be validated if combined with a long-clip safety gate to avoid reverting A20's `1790` rescue. Keep A20 default only if its WER trade (+0.26/+0.82 pp) is acceptable; otherwise keep U24.

## 4. Caveats

- Small evaluation sets: Libri 60+30 (626.8 s, 1748 words), long-27 (421.7 s; known-7 + 20 out-of-set 9.8–29.5 s clips), TV (one 43.4 s clip, 164 words), Monsoon6 (36.8 s, 94 words). One word on TV = 0.61 pp; Monsoon6 = 1.06 pp.
- Offline collapse rule (no detector/fallback): ≥2 trailing speech-active zero-token chunks, or Z_K2 pair after ≥3 tokens, or WER≥30% when whole WER<20% (≥50% otherwise); degraded = non-collapsed WER≥20%.
- Shared host contention: enc RTF and chunk ms differ across protocol passes (U24 0.165, A20 0.214, RAMP 0.224, A32 0.241); paced first-token/lag use measured wall times and inherit this noise. Structural burst first-token/window-lag differences are load-independent.
- Repo working tree was being modified concurrently by another agent; we pinned explicit `graph_opts=('linpos_cache','dw_exact','nomask')`, `use_iobinding=False`. Fresh U24/A20 transcripts matched `latency_sweep` 90/90 exactly, so comparisons to wave-9 numbers are sound.
- Router analysis is offline splicing of full A20/U24 run chunk pieces (no TDT cascade between retried chunks), complemented by the real gated run (`gated_results.json`, 683.5 s under lock) which quantifies cascade/state effects. Threshold/CV numbers use Libri90 as train/eval; long-27/TV are out-of-set checks. No sklearn; scipy L-BFGS logistic regression (10-fold grouped-by-utterance CV).
- Heavy-lock waits: the main protocol run held the lock 12:18–13:06 after ~1 h of polling behind other agents; the gated run held it 13:44–13:53 after ~3 h of total queueing. Temp files were kept small (no model copies; main_results.json ~21 MB, gated_results.json ~11 MB).

## 5. Files (all in `%LOCALAPPDATA%\Temp\opencode\wave10_sel\`)

- `REPORT.md` (this file)
- `protocol_table.json` / `protocol_table.csv` — protocol rows (U24, A20, RAMP, A32, + gated when present)
- `router_table.json` / `router_table.csv` — fixed/selected router rows + gated actual rows when present
- `main_results.json` — fresh per-utterance/chunk/token records + summaries (U24, A20, RAMP, A32 on Libri90, long-27, TV+Monsoon6)
- `router_analysis.json`, `gated_specs.json` — disagreement tables, univariate AUCs, fixed policies, single-feature rules, logistic-regression CV, selected gated specs
- `utt_level_router.json` — utterance-level offline escalation analysis
- `gated_results.json` — real gated A20→A24 run (2 routers × Libri90/long-27/TV+Monsoon6)
- `offline_gated_pacing.json` — offline pacing estimate for gated routers
- `preview_existing.json` — offline preview on wave-9 latency_sweep traces
- Scripts: `w10lib.py` (driver, GreedyTDT with snapshot/stats, pacing, collapse classification), `run_main.py`, `analyze_router.py`, `routers.py`, `analyze_utt_level.py`, `run_gated.py`, `offline_gated_pacing.py`, `build_tables.py`, `inspect_main.py`, `inspect_gated.py`, `report_numbers.py`, `print_rules.py`, `smoke.py`, logs `run_main_w1.log`, `run_gated.log`, `router_analysis.log`.

## 6. Reproduction (temp only)

```powershell
cd "$env:LOCALAPPDATA\Temp\opencode\wave10_sel"
python -X utf8 run_main.py --protocols U24,A20,RAMP,A32 --sets libri90,long27,tvmonsoon6 --out main_results.json --log run_main.log
python -X utf8 analyze_router.py
python -X utf8 analyze_utt_level.py
python -X utf8 run_gated.py --specs gated_specs.json --out gated_results.json --sets libri90,long27,tvmonsoon6
python -X utf8 build_tables.py
python -X utf8 report_numbers.py
```
