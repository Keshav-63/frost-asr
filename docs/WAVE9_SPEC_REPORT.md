# Wave-9: speculative / early-commit & agreement-gating for zero-accuracy-loss latency

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Temp-only research (no repo edits).** Directory: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave9_spec\`  
Date: 2026-12-18/19. Data: saved `provisional_display` traces + existing whole-file/fallback evals + ORT confidence probe under `heavy_eval.lock`.

---

## 1. Bottom line

1. **No strategy meets "no single accuracy point lost" strictly for earlier *committed* tokens.** The only strictly lossless states are (a) exact U24 itself, or (b) earlier text that never becomes committed text (the current dim `M8` / `U8` provisional tail, which is replaced by U24).
2. **M8==U8 agreement is common but a weak predictor of U24.**
   - Main 6 clips, 54 full feed chunks: **25/54 (46.3%) chunks are token-identical between M8 and U8**, but only **7/54 (13.0%) chunks are identical across all three M8==U8==U24**; of the 25 agreed chunks, **18 (72.0%) change at U24 verification** and only **78/200 agreed tokens (39.0%)** match U24 at the same token position (token edit distance is much smaller because most differences are boundary shifts: 25 edits / 200 tokens = 12.5%; 27 word edits).
   - If agreement-gated tokens were treated as immutable commits, final WER on the main 6 rises from **3.28% (U24) to 7.66% (+4.38 pp)**; on 10 clips (6 main + 4 extra-long) it rises from **2.91% to 8.01% (+5.10 pp)**. The stricter commit variants do not fix this: boundary-clean exact (`A3`) +4.74 pp main6, 2-chunk consensus (`A4`) +2.19 pp main6, single-stream M8 (`T1`) +5.47 pp, single-stream U8 (`T2`) +1.09 pp. The one zero-final-WER gate (`A7`, prefix-consistent pending overlay) never commits tokens: it only exposes a small pending suffix (main6 65/472 tokens, 9/54 chunks; TV only 6 tokens) that is dropped unless U24 confirms it, and 50% of promoted chunks still change at U24 boundaries. **So no immutable commit gate is lossless.**
   - **As a revisable "tentative bright" tier**, every gated strategy keeps the final transcript exactly U24 (0.00 pp loss), but revisions are the norm: exact agreement changes at **72.0% (18/25)** of promoted chunks on main6 / **76.2% (32/42)** on all10; single-stream U8 changes at **82.1% (69/84)** of promoted chunks (word-level). Agreement gating reduces coverage a lot while barely reducing revision churn.
   - **Single-stream U8 is more accurate than M8==U8 gating when frozen** on main6 (immutable WER 4.38% vs 7.66%): the agreement filter often selects *shared* A=8 errors and boundary quirks (e.g. TV "T V", the extra "This" at chunk 4, split words). Agreement between correlated cheap streams is not a reliability certificate.
3. **What is strictly zero-loss and already works:** the current **display-only dim provisional** (M8 default, U8 opt-in). It shows text ~1.0–1.2 s earlier wall-clock (first text 2.17–2.22 s vs 3.37–3.56 s) and leaves committed tokens/frames 100% identical (6/6 clips). It is not an earlier commit.
4. **Honest UI-level semi-commit:** a three-tier display: (i) **verified/committed** = exact U24 (append-only, used for copy/export/evidence); (ii) optional **fast / unverified** text that is visually distinct from committed (e.g. amber/solid underline + explicit "unverified — may revise" label, `aria-live` off), may come from U8 or an agreement gate, is always replaced by U24 when it arrives, and is never mixed into verified exports/evidence; (iii) dim provisional tail. Calling tier (ii) "committed" or "bright" would be dishonest. If revision churn is unacceptable, do not ship tier (ii) at all; keep dim + final pass.
5. **Final refinement recommendation:** keep **fallback-only as the default Auto mode**, and expose an optional **"Final pass"** toggle (Off / Auto / Always; Sync at Stop or Async refine-after-final). Enable Always/Async by default for **file upload/batch/export and long recordings**; make it opt-in for short live microphone utterances. Whole-file is better on average and much better on TV/long/hard clips, but not universally: on 90 Libri clips 6 get better, **2 get one word worse**, 82 tie; corpus WER 2.46% vs 2.75% (CI includes 0), TV 1.22% vs 3.66%, Monsoon6 equal 6.38%, long40 2.32% vs 4.09%, known7 2.62% vs 13.48%. On the main 6 probe clips whole-file scored **0.73% vs U24 3.28% (−2.55 pp)** and took **0.18–1.35 s per Libri clip, 4.43 s for TV (RTF 0.074–0.102; total 7.23 s / 75.80 s = 0.0954 RTF)** — the optimistic 0.1×duration held on the current run; an earlier contended run took 10.57 s on TV (0.244 RTF) and is kept as an upper bound. Label the result ("Final pass — whole-file"), update structure/exports from the refined raw, and keep the streaming final available for comparison/undo.

---

## 2. Data and method

### 2.1 Traces used

| Source | Contents | Use |
|---|---|---|
| `%LOCALAPPDATA%\Temp\opencode\provisional_display\main_raw.json` | 6 clips, realtime-paced 100 ms ticks: committed-only baseline, dual U24+M8, dual U24+U8. Per-chunk feed/finish events, tokens, frames, wall/intrinsic timings. Clips: test-clean 0 (3.50 s), 873 (3.91 s), 1746 (7.92 s); test-other 0 (2.10 s), 1469 (15.01 s); tv 0 (43.37 s). 75.81 s, 274 normalized ref words. | Token/frame agreement, chunk-level gates, latency lead, revision simulation. |
| `...\provisional_display\quality_raw.json` (`extra_long`) | 4 unpaced long clips: test-clean 436 (8.87 s), 1308 (13.72 s), 1744 (12.45 s; U8 collapse at chunk 5), test-other 1468 (11.28 s). U24/M8/U8 token streams. | Additional 33 feed chunks / 138 ref words to test risk outside the main 6. Unpaced: no wall lead. |
| `...\stateful_validate\task1_tv_monsoon.json`, `...\combined_stream\eval_baseline.json`, `...\eval_sweep_q16.json`, `...\stateful_harden\fallback_results.json` | Whole-file single-shot vs U24 streaming results. | Final-pass cost/benefit. |
| `ort_probe.json` (this dir) | Per-token TDT joiner margin / p_blank / p_tok for M8/U8/U24 on the 6 main clips + whole-file pass timing. | Confidence-based early-emission check (completed). |

All 10 clips: 87 eligible full-feed chunks, 723 M8 feed tokens (main6: 54 chunks, 472 M8 tokens; extra4: 33 chunks, 251 tokens). "Feed" chunks are the full Q=16 chunks computed during streaming; the final tail chunk is produced only at `finish()` and is not available for early promotion. U24 chunks are exact references for both "commit" and revision checks.

### 2.2 Timing model

- U24 (Q=16, A=24) full chunk `c` needs window end `0.08·(16c+40)` = **1.28c + 3.20 s**; M8/U8 (Q=16, A=8) chunk `c` needs **1.28c + 1.92 s**. Intrinsic lead = **exactly 1.28 s per chunk**.
- At the tick when provisional chunk `c` is ready, committed U24 has just committed chunk `c-1` (U24 chunk `c-1` is ready at `1.28(c-1)+3.20 = 1.28c+1.92`, the same audio-ready time). So the verified base ends at chunk `c-1`; chunk `c` is the frontier. That makes **chunk-local agreement** the natural gate, and it also means any promoted chunk `c` is overwritten by U24 chunk `c` at the next cadence tick (~1.28 s later).
- Measured wall lead in the existing dual runs (`committed chunk wall − provisional feed chunk wall`, 54 main feed chunks, dual M8 run): **mean 1.038 s, p50 1.069 s, p90 1.146 s** (min 0.282 s on the short clip where committed runs at finish; max 1.418 s). First-chunk lead on the 5 clips >3.2 s: ~1.4 s.
- A real agreement gate needs **three sequential streams** on the same ORT session (U24 + M8 + U8) before it can decide. The second provisional encoder call adds ~0.20 s after the first, so realistic wall lead for an agreement-gated chunk is **~0.85–0.95 s** (not 1.28 s). Intrinsic statements below use 1.28 s; wall estimates use the measured 1.07 s p50 minus ~0.20 s for the third stream.
- Three-stream compute: U24+M8 measured enc RTF 0.348 (committed 0.210 + prov 0.139); adding U8 ≈ +0.14 → **~0.49 enc RTF**, boundary mean ~0.67 s / p95 ~0.78 s (still < 1.28 s cadence; ~0.47 s headroom vs ~0.68 s for dual). Host contention risk increases.

### 2.3 Metrics and definitions

- **Token/frame agreement:** chunk token sequences by sentencepiece token ID; same-position token match vs U24 chunk; frame-level same-frame token-sequence equality; global cumulative common token prefix.
- **Revision:** at the moment U24 chunk `c` replaces a promoted chunk, (a) token-level revision if token ID sequence differs, (b) word-level revision if normalized visible line (verified base + promoted raw vs verified base + U24 raw) differs; edits = Levenshtein on words / tokens. "Early-snapshot word edits" = word edits between verified base and base+promoted raw immediately after promotion (shows temporary boundary artifacts while the chunk is on screen).
- **Immutable-gate WER:** counterfactual final text if promoted chunks were frozen (never revised) and un-promoted chunks/tails used U24. This is the strict test of "committing" gated tokens. **Revisable-tier WER:** final text always U24 (exact), and the cost is revision churn, not WER.

---

## 3. Agreement measurements

### 3.1 Main 6 clips (paced, feed chunks)

| Clip | Dur s | Feed chunks | Feed tokens M8/U8/U24 | Exact chunks M8==U8 | LCP tokens sum | Zero-LCP chunks | Global LCP (tokens) | Token alignment M8/U8, M8/U24, U8/U24 | Frame-level: blank / same / diff-emit / one-blank |
|---|---:|---:|---|---:|---:|---:|---:|---|---|
| test-clean:0 | 3.50 | 2 | 13/14/14 | 1/2 | 8 | 1 | 0 | 0.786 / 0.786 / 1.000 | 14 / 8 / 1 / 9 |
| test-clean:873 | 3.91 | 2 | 22/22/22 | 2/2 | 22 | 0 | 22 | 1.000 / 1.000 / 1.000 | 10 / 15 / 3 / 4 |
| test-clean:1746 | 7.92 | 5 | 33/33/32 | 3/5 | 27 | 1 | 33 | 1.000 / 0.970 / 0.970 | 44 / 30 / 0 / 6 |
| test-other:0 | 2.10 | 1 | 0/9/8 | 0/1 | 0 | 1 | 0 | 0.000 / 0.000 / 0.667 | 8 / 0 / 0 / 8 |
| test-other:1469 | 15.01 | 11 | 99/93/95 | 5/11 | 56 | 4 | 4 | 0.889 / 0.899 / 0.968 | 62 / 68 / 8 / 38 |
| tv:0 | 43.37 | 33 | 305/302/303 | 14/33 | 185 | 8 | 6 | 0.928 / 0.931 / 0.960 | 194 / 223 / 28 / 83 |
| **Total / pooled** | 75.81 | **54** | **472/473/474** | **25 (46.3%)** | **298 (63.1% of M8 feed tokens)** | **15 (27.8%)** | **65 (13.8%)** | **M8/U8 0.924; M8/U24 0.924; U8/U24 0.964** | **332/344/40/148 of 864 core frames** |

- **Frame-level pooled:** 38.4% of core frames both blank; 39.8% both emit the identical token sequence; 4.6% both emit different tokens; 17.1% one stream emits while the other is blank. Same-frame token positions match 357/472 (75.6%). M8 and U8 are highly correlated (frame agreement 78.2% when counting both-blank + same-nonblank, or 92.4% token sequence alignment), yet far apart whenever a single token/boundary differs.
- **Chunk-level LCP distribution (54 feed chunks):** exact 25 (46.3%; one M8-blank/U8-nonblank chunk, no both-blank chunks); nonempty both 53; 15 chunks have LCP=0 (27.8%); LCP token sum 298; mean 5.52, median 6 tokens per chunk (min 0, max 14); mean LCP fraction per clip varies 0.0 (short) to 1.0 (clean:873).
- **Global cumulative common prefix** is the strict append-only "they agree on the whole prefix" measure: clean:873 = 22 tokens, clean:1746 = 33, test-other:1469 = 4, TV = 6, clean:0 = 0, test-other:0 = 0. It stalls at the first divergence forever (TV stalls at "This one brand is": M8 later says "finely" vs U8 "finally"; other:1469 stalls at "The Pacific..." case/punctuation split; clean:0 diverges at token 0 "Record" vs "Concorde"). Sum 65/472 (13.8%).
- **Agreement vs U24 within the 25 exact-agree chunks:** only **7/25** are also token-identical to the U24 chunk; **16/54** feed chunks M8==U24 exactly, **8/54** U8==U24 exactly, **7/54** all three. Of the 200 tokens in M8==U8 chunks, **78 (39.0%)** equal U24 at the same position, but only **25 token edits (12.5%)** and **27 word edits** are needed at verification because most mismatches are 1–2 token boundary shifts.

### 3.2 Extra-long unpaced clips

| Clip | Dur s | Feed chunks | Feed tokens M8/U8/U24 | Exact M8==U8 | LCP tokens | Global LCP final / trajectory | Note |
|---|---:|---:|---|---:|---:|---|---|
| test-clean:436 | 8.87 | 6 | 46/47/47 | 1/6 | 24 | 11: [5,11,11,11,11,11] | stalls at "she" case / partial |
| test-clean:1308 | 13.72 | 10 | 68/68/68 | 4/10 | 42 | **68**: [7,13,19,28,34,40,45,55,61,68] | streams token-identical for all 68 feed tokens; A7 exposes all 68 early but 4/10 boundaries drop/re-show words; final stays U24 (5.7%) |
| test-clean:1744 | 12.45 | 9 | 69/46/69 | 5/9 | 45 | 24: [7,16,24,24,24,24,24,24,24] | **U8 collapse** flagged chunk 5 (`zero_run_2`); U8 feed tokens 46 vs M8 69; agreement blocks most post-collapse promotions |
| test-other:1468 | 11.28 | 8 | 68/67/67 | 7/8 | 65 | 36: [3,11,20,30,36,36,36,36] | mostly agreed; global LCP stalls after a few chunks |

Global prefix behavior has huge clip-to-clip variance (0–68 tokens on 10 clips); it is not a reliable latency mechanism without a per-clip oracle.

---

## 4. Strategy simulations (Task 1)

### 4.1 Summary table — 10 clips (6 main + 4 extra-long), 87 feed chunks, 723 M8 feed tokens

All strategies below are **revisable "tentative bright"/semi-commit** unless marked immutable; **A7 is a non-committing pending overlay** (zero final-WER risk by construction). U24 exact baseline WER: **2.91%** (12/412 words) on all 10; 3.28% (9/274) main6; 2.17% (3/138) extra4.

| Strategy | Promoted chunks (main6 / all10) | Promoted tokens (main6 / all10) | Token same-pos match vs U24 | Revised chunks at U24 (tok-level / word-level) | Token / word edits at verification | Immutable WER all10 (Δ vs U24) | Immutable WER main6 (Δ) | Avg gain all main6 chunks (intrinsic) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1** tentative M8 all feed chunks | 53/54 / 86/87 | 472 / 723 | 50.1% | 74.4% / 73.3% | 109 / 91 | 7.04% (+4.13 pp) | 8.76% (+5.47 pp) | 1.26 s |
| **T2** tentative U8 all feed chunks | 54/54 / 84/87 | 473 / 701 | 38.1% | 86.9% / 82.1% | 116 / 104 | 3.88% (+0.97 pp) | 4.38% (+1.09 pp) | 1.28 s |
| **A1** exact chunk M8==U8 | 25/54 / 42/87 | 200 / 333 | 39.6% | 76.2% / 76.2% | 43 / 48 | 8.01% (+5.10 pp) | 7.66% (+4.38 pp) | 0.59 s |
| **A2** chunk LCP (M8,U8) | 39/54 / 63/87 | 298 / 474 | 47.9% | 74.6% / 73.0% | 89 / 73 | 12.38% (+9.47 pp) | 14.23% (+10.95 pp) | 0.92 s |
| **A3** exact + clean boundary | 16/54 / 27/87 | 130 / 210 | 42.9% | 77.8% / 77.8% | 28 / 28 | 7.04% (+4.13 pp) | 8.03% (+4.74 pp) | 0.38 s |
| **A4** exact + prev chunk exact | 14/54 / 26/87 | 112 / 204 | 43.6% | 73.1% / 73.1% | 24 / 26 | 5.10% (+2.18 pp) | 5.47% (+2.19 pp) | 0.33 s |
| **A5** exact + clean + prev exact | 9/54 / 18/87 | 76 / 139 | 46.0% | 72.2% / 72.2% | 17 / 16 | 5.10% (+2.18 pp) | 5.11% (+1.82 pp) | 0.21 s |
| **A6** LCP + clean boundary | 27/54 / 43/87 | 208 / 320 | 50.3% | 76.7% / 76.7% | 59 / 44 | 10.19% (+7.28 pp) | 12.04% (+8.76 pp) | 0.64 s |
| **A7** prefix-consistent pending overlay | 9/54 / 28/87 | 65 / 198 | by construction | **50.0% / 50.0%** (drop/re-show) | 19 / 14 | **2.91% (+0.00 pp)** (final always U24) | **3.28% (+0.00 pp)** | 0.21 s |

Notes: all `A*` need the third (M8+U8) stream; `T*` need only the current dual stream. For `T1`, the one unpromoted feed chunk is the short clip where M8 is empty; `T2` covers all 54 main chunks (U8 nonempty on short clip) but fails to promote 3 extra-long chunks during U8's collapse (30/33 promoted, 228/251 tokens). `A7` counts distinct tokens ever exposed ahead of U24 (not sum of pending lengths); 3/4 of its extra-clip exposure is one clip (clean:1308, 68 tokens). `A7` is a non-committing pending overlay, not a commit; its "immutable" column is zero only because pending tokens are never frozen into final.

### 4.2 What the numbers mean

- **Agreement gating cannot be an immutable commit.** Every commit variant that actually freezes promoted tokens (T1, T2, A1–A6) produces a positive WER delta. The smallest regression among the agreement gates is **A4: +2.19 pp** (main6; U24 WER 3.28% → 5.47% ≈ +67% relative error), and even A5/A4 with 2-chunk consensus revise 72–73% of chunks. **A7 is the exception that proves the rule:** by only showing pending tokens beyond the verified U24 prefix while U24 is a prefix of the common M8/U8 stream, and dropping pending extras whenever U24 cuts earlier, no wrong token ever enters the final text (final = U24 exactly, 0.00 pp even without a "revision" step). But that is precisely because A7 **does not commit** pending tokens: it is a conditional overlay with tiny coverage on TV/other clips (6 tokens on TV, 4 on other:1469, 0 on clean:0 and short clip), and even on clean:1308 where it exposes 68 tokens, 4/10 verification boundaries still drop/re-show words (`revCh=4`, 4 word edits) when U24 chunk cuts shift. Its main6 average gain is only 0.21 s; extra-long coverage is dominated by one clip (clean:1308 68/133 extra tokens). It is a candidate upgrade to the dim tail, not a commit strategy.
- **Why exact agreement fails:** three failure modes, all observed:
  1. **Shared errors** where both A=8 streams are confidently wrong together. TV chunk 0–3: M8/U8 say "finly"/"T V problem we all f"+"ace." while U24 says "fin"/"TV problem we all"+" face."; TV chunk 4 both emit "This" while U24 emits nothing (it moves "This" to chunk 5). Both A=8 streams share the same chunk boundary and most encoder computation, so their errors are correlated.
  2. **Boundary shifts across chunks** (the dominant source of revision churn, not necessarily wrong words): test-clean:873 c0 agreed "Ambrose met me at the" while U24 c0 holds "the" for c1, so freezing c0 while U24 c1 adds "the" gives "at the the bottom..."; clean:1746 c1 agreed "impelled to cast sin" vs U24 c1 "impelled to cast s" (the "in" continues in c2); TV c11 "the TVs..." vs U24 "of the TVs..." (U24 puts "of" at start of c11); TV c26 "s open crazy fast." (continues "app" from previous chunk in provisional but U24 boundary committed "The" only) → visible line "The s open..." until U24 replaces it; TV c27/c28 punctuation and "If" shifts.
  3. **Dangling fragments / splice artifacts:** chunk-local LCP or exact gates often promote tokens ending mid-word or missing the word's first token, e.g. "f", "ace.", "s open", "ent you press...". A clean-start filter only catches start-of-chunk gluing, not end-of-chunk fragments or missing leading words; requiring complete-word endings promoted **0/54** chunks in this data (chunks usually end mid-word).
- **Why T2 (U8-only) beats A1 (M8==U8) when frozen:** T2's immutable WER delta is +1.09 pp main6 vs A1's +4.38 pp, even though T2 revises more chunks (82.1% vs 76.2%). Agreement selects chunks where M8 and U8 both made the same choice, which disproportionately includes shared errors and boundary quirks; U8 alone has lower full WER (3.65% vs M8 10.58% main6), so promoting all U8 chunks and letting U24 replace them produces less final damage. This is a small-sample observation (6/10 clips) but it directly contradicts the intuition that agreement = higher precision.
- **Consensus does not rescue it:** A4/A5 (previous chunk exact) lower coverage to ~20–30% and revisions stay ~72–73%; because shared errors often persist across consecutive chunks (e.g. TV c2–c4 all exact, all revised/extra), a streak rule does not filter them.

### 4.3 Selected concrete revisions (main6, exact-chunk gate)

| Clip/chunk | M8==U8 promoted raw | U24 chunk raw | Token / word edits at verification |
|---|---|---|---:|
| tv c02 | `V problem we all f` | `V problem we all` | 2 / 3 (fragment `f`, split "T V") |
| tv c03 | `ace.` | ` face.` | 1 / 2 |
| tv c04 | `This` | `` (blank) | 1 / 1 (shared insertion; dropped at U24) |
| tv c11 | `the TVs have sluggish U` | `of the TVs have sluggish U` | 1 / 1 (missing "of") |
| tv c26 | `s open crazy fast.` | `apps open crazy fast` | 2 / 2 ("The s open..." vs "The apps open...") |
| clean:873 c00 | `Ambrose met me at the` | `Ambrose met me at` | 1 / 1 ("the" duplicated if frozen) |
| clean:873 c01 | `bottom of the stairs and showed me` | `the bottom of the stairs and showed me` | 1 / 1 (missing "the" until U24) |
| clean:1746 c01 | `impelled to cast sin` | `impelled to cast s` | 1 / 1 (split "sin"/"s"+"in") |
| clean:1746 c04 | `that moved him was the wish` | `that moved him was the w` | 1 / 1 |
| other:1469 c03 | `its meat is not so delic` | `that its meat is not so de` | 2 / 2 |

Revision churn is not the same as final WER loss: many tentative-bright lines show the *correct eventual words* earlier (clean:1746 c01 "sin" is right; TV c2+c3 together form "face."), then flicker when U24 re-partitions them. That is still visible churn for a user and disqualifies calling it "committed". A user-facing "fast text" tier must be visually and semantically distinct from verified text.

### 4.4 Dual-phase staggered chunk streams (analytic only)

No phase-shifted trace exists in saved data, and a phase-shifted encoder needs its own ORT schedule (conv/KV state offset from frame 8) — we did **not** run a new ORT eval for it under the contended lock. Timing arithmetic:

- Phase-0 A=8 chunk `c` (core frames `[16c,16c+16)`) is ready at `1.28c+1.92 s`.
- Phase-8 A=8 chunk covering the second half of U24 chunk `c` (core `[16c+8,16c+24)`) is ready at `1.28c+2.56 s`; that is the latest check needed to cross-verify all of U24 chunk `c` (the first half is covered by the prior phase-8 chunk, ready earlier at `1.28c+1.28 s`).
- U24 chunk `c` is ready at `1.28c+3.20 s`. Therefore even with instantaneous compute, full-overlap cross-phase agreement can fire at most **0.64 s earlier** than U24; after sequential compute for the second provisional stream (~0.20–0.40 s) the realistic wall lead is **~0.2–0.4 s**, less than half of M8/U8 cross-config gating (~0.85–0.95 s wall / 1.28 s intrinsic).
- Error/revision behavior is unmeasured, but both streams are still A=8 lookahead drafts sharing the same encoder weights; there is no reason to expect higher precision vs U24 than M8/U8 agreement, and phase-offset chunk boundaries add their own re-tokenization differences. Cost is the same 3-stream ~0.49 enc RTF as A1.
- **Verdict:** not recommended; analytic timing already loses to cross-config M8+U8 agreement. Only worth revisiting if a trained/phase-specific config is shown to agree with U24 much more reliably.

### 4.5 Confidence-based early emission (TDT joiner margins / blank probs)

**Probe completed** (`ort_probe.py` → `ort_probe.json`, 6 main clips; lock held ~71 s after waiting; threads=2; in-memory graph `graph_opts=("linpos_cache","dw_exact")`). The probe reproduced the saved token streams token-for-token (sanity check found no differing tokens; only trailing empty chunks are grouped differently). Per-token TDT joiner confidence was captured from the softmax over 1025 vocab logits at each emit.

**Token confidence distributions (feed chunks):**

| Stream | tokens | mean margin (top1−top2) | p10 / p50 / p90 margin | p50 / p90 p_blank | mean p_tok | AUC margin / p_tok / p_blank for predicting same-position U24 match |
|---|---:|---:|---|---|---:|---|
| M8 | 472 | 8.53 | 2.50 / 8.80 / 13.50 | 1.5e-5 / 0.0040 | 0.965 | 0.530 / 0.529 / 0.548 |
| U8 | 473 | 7.88 | 2.86 / 7.90 / 12.21 | 1.0e-4 / 0.0102 | 0.971 | 0.484 / 0.481 / 0.516 |

AUC ≈ 0.5 means **joiner confidence is essentially at chance for distinguishing tokens that match U24 from those that do not** (the mismatch label is dominated by boundary shifts and shared errors, not low-confidence emissions). Greedy emitted tokens are already saturated: median p_blank is 1.5e-5 (M8) / 1.0e-4 (U8); p_tok averages ~0.97. High-confidence chunks still revise: e.g. clean:1746 c04 has min margin 8.56, mean margin 10.32 and min p_tok 0.9996, yet its "wish" becomes U24 "w" (boundary shift); clean:873 c00/c01 have min margins 4.01/5.46 and mean margins 8.32/11.63; TV c02 ("V problem we all f") has min margin 2.89/mean 7.08, TV c11 ("the TVs...") min 1.82/mean 9.91, TV c29 min 4.54/mean 9.19. Conversely unrevised chunks are not more confident: TV c12 mean margin 10.30, c13 11.66, c32 10.22; TV c14 has min margin 0.42/mean 9.89 and is unchanged. Only TV c04 ("This", mean margin 0.85, p_tok 0.64) is low-confidence among revised exact-agree chunks; confidence would veto that one insertion but not the other 17 revised chunks.

**All-or-nothing chunk gates sweeping confidence (feed chunks, all 10 clips; immutable WER = if the chunks had been frozen; U24 2.91% = 12/412):**

| Gate (every token in chunk must pass) | Chunks / tokens | Token same-pos match | Revised chunks tok / word | Token / word edits at verification | Immutable WER (Δ vs U24) |
|---|---:|---:|---:|---:|---:|
| M8 margin ≥ 3.0 | 17 / 147 | 59.9% | 58.8% / 76.5% | 12 / 24 | 6.20% (+2.92 pp) |
| M8 margin ≥ 5.0 | 11 / 94 | 59.6% | 63.6% / 90.9% | 8 / 20 | 5.47% (+2.19 pp) |
| M8 margin ≥ 6.0 | 7 / 52 | 76.9% | 42.9% / 85.7% | 3 / 11 | 4.38% (+1.09 pp) |
| M8 margin ≥ 8.0 | 2 / 15 | 93.3% | 50.0% / 100.0% | 1 / 5 | 3.65% (+0.36 pp) |
| U8 margin ≥ 3.0 | 22 / 189 | 40.2% | 81.8% / 81.8% | 26 / 30 | 7.30% (+4.01 pp) |
| U8 margin ≥ 5.0 | 11 / 94 | 33.0% | 90.9% / 100.0% | 13 / 19 | 7.66% (+4.38 pp) |
| U8 margin ≥ 6.0 | 6 / 47 | 66.0% | 83.3% / 100.0% | 5 / 13 | 5.47% (+2.19 pp) |
| U8 margin ≥ 8.0 | 0 / 0 | — | — | 0 / 0 | 3.28% (+0.00 pp; no gain) |
| exact M8==U8 + margin ≥ 3.0 | 11 / 101 | 47.5% | 72.7% / 81.8% | 10 / 16 | 6.20% (+2.92 pp) |
| exact M8==U8 + p_tok ≥ 0.95 | 11 / 101 | 47.5% | 72.7% / 81.8% | 10 / 16 | 6.20% (+2.92 pp) |
| U8 p_tok ≥ 0.95 | 21 / 181 | 37.6% | 85.7% / 85.7% | 26 / 30 | 7.30% (+4.01 pp) |
| U8 p_blank ≤ 0.01 | 23 / 204 | 44.1% | 73.9% / 78.3% | 22 / 29 | 8.39% (+5.11 pp) |
| M8 p_blank ≤ 0.01 | 24 / 214 | 57.0% | 70.8% / 79.2% | 25 / 38 | 8.76% (+5.47 pp) |

(Full 44-point sweep in `confidence_results.json`.) No threshold gives zero revisions or zero immutable WER loss. Raising thresholds collapses coverage; the best-looking delta (M8 margin≥8, +0.36 pp) keeps only 15 tokens / 2 chunks with 100% word-revision churn. Several confidence gates are **worse** than the unfiltered stream (U8 margin≥3: +4.01 pp vs unfiltered U8 +1.09 pp), because they keep high-confidence boundary shifts and drop harmless chunks. **Verdict for (c): TDT joiner margin/blank confidence does not enable lossless early commits; it is at best a weak veto for a revisable "fast text" tier and needs calibration on larger data.**

### 4.6 Latency gain summary (per promoted chunk)

- Intrinsic: **1.28 s** earlier than U24 chunk `c` for any A=8 chunk (window 1.92 s vs 3.20 s).
- Measured two-stream wall lead (single provisional + U24): **mean 1.038 s, p50 1.069 s, p90 1.146 s**; first-chunk lead on 5 long clips ~1.36–1.42 s (short 2.10 s clip 0.28 s).
- Three-stream agreement gate: subtract ~0.20 s for the second provisional encoder call → **~0.85–0.95 s** realistic wall lead per promoted chunk. First text only improves if chunk 0 is promoted; exact gating does that on **2/6** main clips (clean:873, clean:1746), T2/U8-only on 6/6 (including the short clip), A2/A7 on 4/6.
- Average over all main6 feed chunks: T1/T2 ~1.26–1.28 s; A1 0.59 s; A2 0.92 s; A3 0.38 s; A4 0.33 s; A5 0.21 s; A6 0.64 s; A7 0.21 s. These averages are intrinsic; multiply roughly by 0.70–0.75 for three-stream wall-realistic gains on A*.

---

## 5. Optional final whole-file refinement at Stop (Task 2)

### 5.1 Accuracy evidence: always-refine vs fallback-only

| Corpus / set | n / audio | Streaming U24 WER | Whole-file single-shot WER | Δ | Per-utterance (whole vs U24) | Source |
|---|---:|---:|---:|---:|---|---|
| Libri test-clean 60 | 60 / 417.7 s | 2.63% (2.629%) | **2.54%** | **−0.09 pp** (95% paired-bootstrap CI −0.38..+0.19) | 2 better / 1 worse / 57 tie | `eval_baseline.json` vs `eval_sweep_q16.json` |
| Libri test-other 30 | 30 / 209.1 s | 2.97% (2.965%) | **2.31%** | **−0.66 pp** (CI −1.70..+0.14) | 4 better / 1 worse / 25 tie | same |
| Libri 60+30 total | 90 / 626.8 s | 2.746% | **2.460%** | **−0.29 pp** (5 fewer word edits) | 6 better / 2 worse / 82 tie | same |
| Main 6 probe clips | 6 / 75.80 s | 3.28% (9/274) | **0.73%** (2/274) | **−2.55 pp** | better on 3 clips (2 exact fixes: clean:0 "Concord", short other:0 "I am from…"; plus TV 1.22% vs 3.66%), 3 ties | `ort_probe.json` (this run) |
| TV 43.37 s | 1 / 43.37 s | 3.66% | **1.22%** | **−2.44 pp** (4 fewer word edits/164) | better | `task1_tv_monsoon.json`; probe confirms 1.22% |
| Monsoon6 | 6 / 36.84 s | 6.38% | 6.38% | 0.00 pp | equal corpus; mixed per clip | same |
| Long out-of-set 40 | 40 / 588.5 s | 4.09% | **2.32%** | **−1.77 pp** | mostly collapse rescue | `stateful_harden/fallback_results.json` |
| Known failure-enriched 7 | 7 / 104.3 s | 13.48% | **2.62%** | **−10.86 pp** | 1 collapse rescued | same |
| 60+30 representative 30 | 30 / 212.9 s | 2.95% | **2.30%** | **−0.65 pp** | — | same |
| Short 16 (1.5–4.5 s) | 16 / 54.3 s | 5.76% | 5.76% | 0.00 pp | equal | same |
| Synthetic silence-padded 2 | 2 / 36.5 s | 1.16% | 1.16% | 0.00 pp | equal | same |

**Fallback-only (current Auto):** runs only when the collapse detector flags (2/95 speech clips = 2.1%): WER long40 4.09→2.81%, known7 13.48→2.25%, sample60_30 unchanged 2.95%, short/synth unchanged. Extra compute 1.52 s + 2.04 s = 3.56 s over 996.5 s = **0.0036 RTF** (0.9–1.2% of streaming compute). It cannot improve non-collapse streaming errors: TV stays 3.66% (misses 1.22%), sample60_30 stays 2.95% (misses 2.30%), long40 stays 2.81% vs whole 2.32%.

**Key honesty points:** whole-file is better on average and dramatically better on TV/long/collapse-prone audio, but it is **not per-utterance monotone**: 2/90 Libri clips lose one word (test-clean:1376, test-other:1455) and 6/90 gain. The 60/30 per-set paired CIs include 0; the TV gain is one 164-word clip. Treat it as a quality option with provenance, not a zero-loss guarantee.

### 5.2 Cost / latency

| Audio length | Typical Libri RTF 0.10 (adds at Stop) | Observed/upper-bound |
|---:|---:|---|
| 5 s | +0.50 s | ~0.5–0.6 s |
| 10 s | +1.0 s | ~1.0–1.2 s |
| 15 s | +1.5 s | ~1.5–2.0 s |
| 43.37 s TV | +4.34 s at 0.10 RTF | **+4.43 s (RTF 0.102) in current probe**; +10.57 s (RTF 0.244) in earlier contended task1 run — use ~0.1× normally, 0.24× as upper bound |
| 6 main probe clips | 75.80 s × 0.0954 = **7.23 s** (0.18–1.35 s per Libri clip; TV 4.43 s) | enc 6.52 s + mel 0.15 s + dec 0.57 s |
| 90-clip corpus | 626.8 s × ~0.10 = **~61.9 s** extra (59.3 s enc + 2.6 s dec; +~0.099 RTF on top of U24's ~0.22 RTF = ~+45% compute) | fallback-only: 3.56 s over 95 clips (~0.0036 RTF) |

- The current probe (quiet moment after lock wait) validates the user's ~0.09–0.10 RTF estimate even on 43.37 s TV (4.43 s, RTF 0.102; 0.18–1.35 s on 2–15 s Libri clips); the earlier task1 TV measurement (10.57 s, 0.244 RTF) is likely host/contention or graph-version variance, so plan UI waits for up to ~0.25×duration on long files as a safety margin.
- **Async refine-after-final** avoids adding this to first-final latency: show the streaming U24 final immediately, start whole-file in the background on the same worker after `final`, then emit `final_replace` with `text_source="whole_file_refine"` when done. Disable export buttons or mark them "refining…" until it completes (or version exports). Sync mode is simpler for file uploads where the user expects the final result only.

### 5.3 Recommendation: "Final pass" toggle, structure and exports

**Recommendation:** expose a **"Final pass"** control with three modes:
- **Off** — streaming U24 final only.
- **Auto (default)** — current fallback-only whole-file on collapse flags; zero extra cost/latency on normal clips.
- **Always (whole-file at Stop)** — run whole-file single-shot for every utterance; for live mic choose **Async** (default) or Sync; for file upload/export default **Always/Async**; auto-suggest Always when audio duration >~10 s or when the user presses Export before finalizing.

**Why this fits the existing architecture (verified in current repo, no edits made here):**
- `StatefulParakeetSession.finish()` already buffers all raw audio (`_audio_buf`), has `_run_whole_file_fallback()` using `mel_frontend` + `single_shot_encode(encoder.session, mel)` + `batch_tdt(...)` (utterance-level normalization, same validated path), and rebuilds `StreamingStructuredView` from fallback raw when `_fallback_text` is set. It only calls it when `collapse_alert` is set; an always/async final pass needs a public method or `finish(refine_always=True)` / `refine_whole_file()` that sets `_fallback_text`, `_fallback_raw`, `_fallback_stats`, and rebuilds the view.
- `experiments/stateful_live_server.py` already emits `final_replace` with `{text, raw, text_source, replaced_commits, replaced_tokens, fallback_elapsed_s, stats, structured, structured_markdown, exports}`; the page already handles `final_replace` by replacing `brightRaw`, clearing dim, re-rendering structure and enabling TXT/MD/SRT/VTT exports. `_structured_payload` builds `{txt, md, srt, vtt}` from the structure snapshot (pure Python, sub-ms; structural report says TV streaming append ~0.39 ms/chunk and formatting ~0.1–0.6 ms; zero ORT cost).
- Therefore the minimal toggle contract:
  - `/api/start`: add `final_pass`: `"off" | "auto" | "always" | "async"` (default `"auto"`; reject unknown). Keep provisional settings unchanged.
  - Worker: after `sess.finish()` / initial final, if `final_pass in ("always","async")` and not already fallback, run whole-file single-shot (for `async`, emit normal `final` first, then run pass and emit `final_replace` with `text_source="whole_file_refine"`; for `always`, run before emitting one `final_replace` with `text_source="whole_file_final"`). Rebuild the structure view from refined raw and emit updated `structured` + `exports`; include `final_pass: {requested, applied, elapsed_s, rtf}` and keep stats/version.
  - UI: add a `Final pass` toggle/select next to view/export; badge result "Final pass (whole-file)" vs "Streaming final (U24)"; while async is running, show "Final pass running…" and disable exports or export labeled streaming version; on `final_replace`, update raw, structured view, and exports (existing handler already does, but generalize the hard-coded "[fallback_whole]" log/status text to use `text_source`). Keep a copy of the streaming final or a "revert to streaming" option for transparency, since 2/90 clips are slightly worse with whole-file.
  - Raw WER/evidence remains computed on the raw committed/refined text; formatted view must not be mixed into WER; structure/exports always derive from whichever final source is current (streaming or refined) and are rebuilt on replacement, never appended.

**When to enable:** enable by default for TV/long-file/batch/offline export and any workflow where the user will wait at Stop; opt-in for live microphone short utterances (extra 0.5–1.5 s at Stop for typical 5–15 s speech, 10+ s for a 43 s file); always keep fallback-only active regardless of toggle so rare streaming collapses are rescued.

---

## 6. Literature and novelty (Task 3)

Detailed cards are in `literature_notes.json`. Key points:

| Work | What it does | Implication for us |
|---|---|---|
| Liu, Spanakis, Niehues, Interspeech 2020 (arXiv:2005.11185) | Introduces **LocalAgreement**: commit longest common prefix of hypotheses from growing input prefixes; 83% latency cut at 1% absolute WER cost on How2. | Agreement gating is established, but on re-decoded prefixes and with a measured accuracy trade-off, not zero-loss. |
| Macháček, Dabre, Bojar, IJCNLP-AACL 2023 Demo (arXiv:2307.14743) | Whisper-Streaming uses LocalAgreement-n with self-adaptive latency; LocalAgreement-2 most effective; revises unconfirmed partial text. | Confirms n=2 agreement is a good heuristic for display and that revisions are inherent until confirmation. |
| Polák et al., IWSLT 2022 (arXiv:2204.06028) | CUNI-KIT comparison of inference-time policies; LocalAgreement strongest. | Independent empirical support for the heuristic, still no exactness certificate. |
| Shangguan et al., Interspeech 2020 (arXiv:2006.01416) | Defines word/segment instability metrics for streaming ASR; quality and stability can trade off. | Justifies reporting revisions/churn separately from final WER; our simulation adds exact immutable-vs-revisable WER deltas vs U24. |
| Leviathan, Kalman, Matias, ICML 2023 (arXiv:2211.17192) | **Speculative decoding**: draft proposes, target verifies in parallel; lossless 2–3× speedup. | Exactness relies on verification not arriving later than drafting. Our U24 verifier arrives 1.28 s *after* the A=8 draft, so promoting before verification is not lossless speculation; waiting for U24 gives no latency gain. |
| Lu et al., 2026 (arXiv:2610.13506) | EAGLE-style **lossless speculative ASR** with Speech-Draft and target verification. | Active 2026 direction, but lossless acceleration is within the decoding step, not earlier wall-clock commit than the target. |
| Lin et al., 2026 (arXiv:2609.08672) | **X2Streaming-ASR**: learns when/what to commit under a single-pass hard-commit constraint; 12–85 ms English endpoint-relative latency. | Hard-commit low latency is achievable with trained policies; a frozen model cannot get this guarantee from post-hoc agreement. |
| Huang et al., 2026 (arXiv:2611.06043) | **Confucius4-R2T2**: Longest Stable Prefix post-training; never modifies earlier output, consistent with full-audio output by construction. | Stable prefixes come from model-level training; post-hoc agreement between two A=8 variants is not LSP consistency with U24. |
| Angelopoulos et al., 2022/2025 (arXiv:2208.02814) | **Conformal risk control** bounds expected monotone loss with calibration data. | The principled route if product accepts *bounded* risk (e.g. expected revision rate ≤ α) for fast text; cannot promise zero error/revisions. |

**What the internet does not appear to have (from this targeted search; not an exhaustive claim):**
- No direct study of **cross-config agreement between two fixed-lag causal-state streams that differ only by lookahead-key masking (M8 vs U8), sharing one frozen encoder/ORT session on a single Q=16 frame grid**, used as a commit gate.
- No direct **token/frame-level audit of agreement-gated semi-commit vs a fixed-lag exact reference stream (U24)** quantifying boundary-shift revisions and immutable-vs-revisable WER deltas. Existing LocalAgreement work re-decodes growing prefixes with offline/attention models and reports WER/BLEU vs latency, not this exact frozen-state dual-stream setup.
- The **negative result** is itself useful: agreement of two correlated cheap streams is not a precision filter (it selects shared errors/boundary quirks), which contrasts with standard LocalAgreement where hypotheses come from *different growing-prefix contexts* of the same model.

---

## 7. Deliverable JSON table

`strategy_table.json` contains the machine-readable rows with the requested columns: **strategy | commit latency gain (s) | token error/revision rate vs U24 | compute cost | accuracy impact | feasibility**, plus `strict_zero_accuracy_loss` and family/description. It currently has 16 rows: S0 reference, D1/D2 current dim displays, T1/T2 tentative bright, A1–A7 agreement gates (A7 is the non-committing prefix-consistent pending overlay), B1 dual-phase analytic, C1 confidence-based (measured, thresholds fail), F1 fallback-only, F2 Final pass always/async. See `strategy_table.json` for full text; the verdict block is reproduced in §1.

Supporting files in this directory:
- `agreement_metrics.json` — per-clip/main+extra frame/token/chunk agreement metrics.
- `strategies_v1.json` — all 10-clip gate simulations, per-clip results and revision rows (A7 corrected by `fix_a7.py` to distinct-exposure pending-overlay semantics).
- `confidence_results.json`, `confidence_summary.json`, `confidence_sanity.json`, `confidence.log`, `ort_probe.json`, `ort_probe.log` — ORT confidence probe (completed; 6 main clips; per-token margin/p_blank/p_tok and 44-point threshold sweep) and whole-file pass timing.
- `final_pass.json`, `final_pass.log` — paired whole-file vs U24 stats, harden groups, cost model, main6 probe summary.
- `literature_notes.json` — reference cards and novelty notes.
- `analyze_agreement.py`, `analyze_strategies.py`, `analyze_final_pass.py`, `analyze_confidence.py`, `build_strategy_table.py`, `ort_probe.py` — reproducible scripts (read-only on repo; all writes in this temp dir).

---

## 8. Caveats and limitations

1. **Small sample:** 6 paced main clips (274 ref words, 54 feed chunks) + 4 unpaced extra-long clips (138 ref words, 33 feed chunks). Per-clip wins/losses are coarse; e.g. 1 word on TV = 0.61 pp. Agreement/revision percentages have wide uncertainty. Results are directional and show mechanism, not production-calibrated rates.
2. **Token equality is boundary-sensitive:** sentencepiece re-partitions words across chunks between A=8 and A=24 (e.g. "sin"/"s"+"in", "the" held to next chunk). Same-position token match understates semantic agreement; therefore we also report token edit distance, word-level revisions, and immutable WER. The boundary churn is real for a committed-looking display even when words are eventually right.
3. **Counterfactual 3-stream timing:** measured wall leads come from existing dual U24+M8 / U24+U8 runs. A real M8+U8 agreement gate needs both provisional runs sequentially on the shared ORT session; estimated wall lead ~0.85–0.95 s is derived (measured 2-stream lead minus ~0.20 s), not directly measured in a 3-stream paced run. Encoder RTF ~0.49 and boundary p95 ~0.78 s are linear estimates from the measured per-stream costs; a real run under host contention should be done before productizing.
4. **Extra-long clips are unpaced:** no wall timings; feed eligibility inferred from `T_new=24/core=16`. U8's collapse on clean:1744 is included as a stress case; in live integration the provisional detector would abort U8 and clear dim after alert, which blocks promotion after chunk 5 (our table counts feed chunks before/around the collapse; live values could differ slightly).
5. **Dual-phase staggered is analytic only** (no phase-shifted ORT trace); error/revision rates not measured. **Confidence-based early emission was measured** with the optional ORT probe on the 6 main clips (§4.5; token streams matched saved traces; joiner confidence near chance, AUC 0.48–0.55; no threshold works).
6. **Whole-file final pass is not per-utterance monotone** (2/90 Libri clips lose one word; per-set paired CIs include 0). TV gain is strong but one 164-word file. Current probe whole-pass RTF was 0.074–0.102 including TV; an earlier contended run took 0.244×duration on TV, so budget up to ~0.25×duration on long files as a safety margin.
7. **No repo edits:** proposed integration points reference the current repo files (`frost/stream/stateful_encoder.py`, `experiments/stateful_live_server.py`, `frost/view/structure.py`) read-only; any implementation must be done separately.
