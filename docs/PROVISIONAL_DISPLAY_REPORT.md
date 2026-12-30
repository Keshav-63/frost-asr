# Display-only provisional stream on top of fixed U24 — simulation report

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Temp-only prototype / research (no repo edits).**  
Artifacts: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\provisional_display\`  
Date: 2026-12-17 · threads=2 (`intra_op=2`, `inter_op=1`) · one shared patched ORT encoder session · `heavy_eval.lock` held for all ORT runs.

## 1. Bottom line

- **A second, cheaper Q=16 / A=8 stream (M8 or U8) sharing the committed U24 ORT encoder session works as a display-only dim tail.**
  - **Committed transcripts are 100% identical to the committed-only baseline**: `text`, `raw`, token sequence `(frame, piece)` and chunk grid all match on 6/6 clips, for both M8 and U8, and in smoke. Unpaced and realtime-paced committed transcripts also match.
  - **First visual text arrives ~1.14–1.19 s earlier averaged over all 6 clips** (M8 2.225 s, U8 2.174 s vs 3.367 s); on the 5 clips >3.2 s it is **~2.17 s vs ~3.55–3.60 s (~1.39 s earlier)**. Intrinsic audio-ready times are 1.926 s vs 3.206 s = **1.28 s earlier**. One 2.10 s clip gets no provisional text from M8; U8 shows text at 2.19 s vs committed 2.41 s.
  - **Visual (dim) token lag drops ~1.0 s wall / ~1.1 s intrinsic**: M8 wall p50/p95 **1.73 / 2.35 s** vs committed **2.77 / 3.52 s** (intrinsic 1.21 / 1.77 s vs 2.41 / 3.13 s).
  - **Cadence remains 1.28 s**; on a clean M8 run every boundary tick was ≤ **604 ms** (mean 472 ms, p95 571 ms, 0/54 over 1.28 s). Extra encoder RTF **+0.139**; total live encoder RTF **0.348** (vs 0.210–0.235 committed-only).
  - **Reconciliation contract holds with zero invariant violations**: dim tokens are shown only for frames ≥ `committed_after`; each committed chunk drops dim tokens with `frame < emitted_after` and keeps the rest. Provisional text stays dim for ~**1.05 s p50** before being replaced/brightened; 6 nonempty tail chunks (plus 2 blank tail chunks) never appear dim and go straight to bright final commits.
- **Quality / stability trade-off:**
  - **M8**: clean long-clip behavior (0 detector flags over 10 clips incl. 43 s TV; token rate matches U24), but it produced **empty text on the 2.10 s short clip** (not flagged by `CollapseDetector` because it requires ≥3 prior tokens) and had **10.58% corpus WER** on this set (driven by that clip and TV errors "finely/finally", "T V", number words).
  - **U8**: much better text on this small set (**3.65% WER**, TV 4.27%, works on short clip), **but collapsed on 1/10 clips** (`test-clean:1744`, 12.45 s; online `zero_run_2` at chunk 5, 3 zero-token speech chunks, 33.3% WER). Prior 90-utt sweep had M8 better than U8 (5.00/5.77 vs 7.54/7.41).
  - **Recommendation:** default **M8** as the display provisional (larger validated WER edge + long-clip stability here), with the provisional collapse guard clearing/hiding dim text on alert; expose **U8** as an opt-in alternate config. Reject **A0** (51.8% WER, 4/6 flagged) and **M4** (16.1% WER, blanks short clip).
- **Stale-prefix display using committed encoder frames cannot help**: committed frames exist only up to `committed_after`; nothing beyond can be displayed before the provisional stream encodes it. Sharing committed mel/normalizer with the provisional encoder is the useful cheap optimization; skipping provisional finish at stop and stopping provisional on detector alert are small additional savings.

---

## 2. Simulation setup

| Item | Value |
|---|---|
| Committed stream | Fixed **U24**: Q=16, A=24, L=128, W=128, `chunk_full`, `hide_lookahead_keys=False`, running causal Welford |
| Provisional candidates | **M8**: Q=16, A=8, L=128, W=128, `chunk_full`, `hide=True`; **U8**: same, `hide=False` |
| Extra probes | M4 (A=4, hide=True), A0 (A=0 — fully causal no conv lookahead) |
| Encoder sharing | One `build_encoder_session(lookahead_q=16, threads=2)` ORT session shared by committed and provisional `StatefulParakeetEncoder` objects; **one active ORT encoder session total**; `session.run` calls strictly sequential |
| Decoder sharing | One `TDTDecoder` shared (stateless ORT dec/joiner); each stream owns its own `IncrementalTDT` state |
| Audio feed | 100 ms ticks (1600 samples), realtime-paced (`sleep` to 0.1 s wall targets). Per tick: **committed stream called first, provisional stream second** so commit timing/cadence has priority |
| Data (main) | 5 Libri from `stateful_validate/sv_lib.py`: `load_libri_raw(3, 2)` → clean idx 0 (3.50 s), 873 (3.91 s), 1746 (7.92 s); other idx 0 (2.10 s), 1469 (15.01 s) + `tv_item()` (43.37 s). Total **75.81 s**, 274 normalized words |
| Extra long stability set | `load_libri_raw(6, 4)`: clean idx 436 (8.87 s), 1308 (13.72 s), 1744 (12.45 s), other idx 1468 (11.28 s) |
| Scenarios run paced | committed-only baseline (`U24`); dual `U24 + M8`; dual `U24 + U8` (all 6 clips each) |
| Lock | `%LOCALAPPDATA%\Temp\opencode\heavy_eval.lock` (mkdir + heartbeat, 15 min stale). Smoke, main, and quality runs each acquired/released cleanly. Main stage 4.1 min, quality stage 2.7 min (after 12 min wait for another holder) |

Data refs: exact Libri transcripts as loaded; TV ref from `results/parakeet06b_v2_local.json["testing_video_text"]`. WER/CER via `frost.wer` (`normalize` marks kept, punctuation/case removed).

> Two large host-contention spikes occurred during paced runs even with the lock: baseline TV tick 160 (`committed` 1673.8 ms → tick 1712.8 ms) and dual_U8 TV tick 96 (`committed` 1303.2 ms + `prov` 954.2 ms → tick 2353.1 ms). They are marked `raw` vs `normal` below; the clean dual M8 run had no spike >600 ms. Paced quality-stage timings were also hit by contention and are **not** used for timing conclusions, only WER/detector results.

---

## 3. Main timing table (realtime-paced, 100 ms ticks, committed-first)

**Latency definitions**
- **First text s** = wall seconds from audio start (t=0) to the first event carrying ≥1 token. 100 ms tick quantization means a chunk whose intrinsic `audio_ready_s` is 1.926 s cannot run before tick 20 (2.0 s); committed 3.206 s cannot run before tick 33 (3.3 s).
- **Visual lag** = `event_wall_s − token.t_s` for provisional **feed-phase** tokens shown dim (dual rows) or committed tokens (baseline row; no provisional). This includes tick quantization, commit-first priority, and processing.
- **Committed lag** = `event_wall_s − token.t_s` for all committed tokens (feed + finish tail) in that scenario. Intrinsic lag (no tick/proc) is in §5.
- **Enc RTF total** = live encoder ORT seconds / audio seconds, summing committed (incl. committed finish tail) + provisional feed chunks. Provisional `finish_after_final` chunks (run only to measure full provisional WER) are excluded, matching live integration where provisional finish is skipped.
- **Chunk ms** = encoder ORT ms per chunk; **boundary** = total 100 ms-tick feed time (mel/norm + enc + dec for both streams) on ticks where ≥1 chunk fires.

| Scenario | First text s (mean; range over 6) | Visual lag p50 / p95 (s) | Committed lag p50 / p95 (s) | Provisional WER | Committed WER | Enc RTF total | Chunk ms: enc mean / p95; boundary mean / p95 / max |
|---|---|---|---|---|---|---|---|
| **Committed-only baseline (U24)** | **3.367** (2.405–3.600); 5 long clips: **3.560** | 2.770 / 3.517 | 2.770 / 3.517 | — | **3.28%** | **0.235** raw (~0.217 normal¹) | 287.7 / 364.1; boundary 341.4 / 390.7 / 1712.8¹ (normal 312.2 / 382.7 / 427.7) |
| **Dual U24 + M8** (display) | **2.225** (2.160–2.486); prov appears on 5/6 clips: **2.173** (2.160–2.201); 5 long clips: **2.173** | **1.726 / 2.349** | **2.759 / 3.444** | **10.58%** (long-5 7.55%) | **3.28%** | **0.348** = 0.210 committed + 0.139 prov | commit 256.3 / 320.2 + prov 194.7 / 224.3; boundary **471.6 / 570.5 / 604.1** (0/54 >1280 ms) |
| **Dual U24 + U8** (alt display) | **2.174** (2.151–2.194); 5 long clips: **2.170** | **1.749 / 2.479** (max 4.294²) | **2.790 / 3.536** (max 4.625²) | **3.65%** (long-5 3.02%) | **3.28%** | **0.384** raw; ~**0.361** normal¹ (≈0.218 + 0.143) | commit 283.2 / 344.8 + prov 214.1 / 251.3 raw² (normal 266.5 / 334.7 + 200.1 / 235.3); boundary 521.1 / 605.6 / 2353.1² (normal **486.5 / 596.2 / 660.4**) |

¹ Baseline raw includes one host spike (1673.8 ms committed chunk on TV). Replacing it with the clean median gives `normal_est_enc_rtf` 0.2169, clean chunk mean 265.0 / p95 342.3 / max 401.4. Dual_U8 similarly has one 1303.2 ms committed + 954.2 ms provisional spike; normal-estimated RTF 0.3608. The dual_M8 run had no spike >600 ms.
² U8's 4.294 s visual lag / 4.625 s committed lag / 2353 ms boundary all come from that single TV tick-96 host-contention spike; excluding it U8's p50/p95 lag is 0.02–0.13 s higher than M8 (same E=24 work, run-to-run noise).

### 3.1 Per-utterance visual timeline (wall seconds)

| Utterance | Dur s | Baseline first commit | M8 first prov text | U8 first text | Baseline lag p50/p95 | M8 visual lag p50/p95 | U8 visual lag p50/p95 | Committed WER | M8 prov WER | U8 prov WER |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| test-clean:0 | 3.50 | 3.600 | 2.166 | 2.151 | 2.149 / 2.984 | 1.418 / 2.202 | 1.511 / 2.261 | 12.50% | 12.50% | 12.50% |
| test-clean:873 | 3.91 | 3.568 | 2.171 | 2.162 | 2.448 / 3.128 | 1.580 / 2.188 | 1.637 / 2.232 | 0% | 0% | 0% |
| test-clean:1746 | 7.92 | 3.526 | 2.160 | 2.190 | 2.605 / 3.405 | 1.627 / 2.281 | 1.590 / 2.220 | 0% | 0% | 0% |
| test-other:0 | 2.10 | 2.405 | **None** → committed final 2.486 | 2.194 | 1.165 / 1.929 | n/a | 1.394 / 1.602 | 22.22% | 100% (empty) | 22.22% |
| test-other:1469 | 15.01 | 3.550 | 2.201 | 2.193 | 2.719 / 3.439 | 1.632 / 2.292 | 1.646 / 2.300 | 0% | 4.00% | 0% |
| tv:0 | 43.37 | 3.557 | 2.168 | 2.156 | 2.925 / 3.763 | 1.770 / 2.398 | 1.846 / 2.931² | 3.66% | 10.37% | 4.27% |

- On the five clips >3.2 s, first visual text mean is **2.173 s (M8) / 2.170 s (U8)** vs **3.560 s** committed-only: **~1.39 s earlier** (includes committed-first priority and 100 ms tick alignment). Theoretical continuous-arrival with no tick: 1.926 + ~0.17–0.20 = ~2.10–2.13 s (prov) vs 3.206 + ~0.24–0.27 = ~3.45–3.48 s (committed).
- **Short clip (2.10 s, test-other:0)** — committed baseline has no streaming chunk before stop, so it commits its 14 tokens at finish (2.405 s). M8's provisional chunk 0 (at 2.19 s) and finish tail both emit **0 tokens** (empty dim never appears; committed final at 2.486 s); not flagged by detector (needs ≥3 tokens before `zero_run_2`). U8 chunk 0 emits 9 tokens at 2.181 s ("From the cutter lying off the coast.") vs committed 2.459 s — a 0.28 s gain on this clip.

### 3.2 TV 43.37 s boundary trace (M8, first 14 feed events / end)

| Wall s | Stream | Chunk (frames) | n tok | Enc ms | Delta text (pieces) |
|---:|---|---|---:|---:|---|
| 2.168 | prov dim | 0 [0,16) | 8 | 159.0 | `This one brand is fine` |
| 3.570 | **commit** | 0 [0,16) | 7 | 262.3 | `This one brand is fin` → bright; old dim chunk 0 dropped |
| 3.754 | prov dim | 1 [16,32) | 9 | 172.0 | `ly fixing the biggest T` (waited 0.184 s behind commit 0) |
| 4.777 | **commit** | 1 [16,32) | 9 | 268.9 | `ally fixing the biggest T` |
| 4.971 | prov dim | 2 [32,48) | 5 | 187.6 | `V problem we all f` |
| 6.101 | **commit** | 2 [32,48) | 4 | 288.2 | `V problem we all` |
| 6.307 | prov dim | 3 [48,64) | 2 | 198.7 | `ace.` |
| 7.353 | **commit** | 3 [48,64) | 3 | 242.2 | `face.` |
| 7.523 | prov dim | 4 [64,80) | 1 | 160.7 | `This` |
| 8.658 | **commit** | 4 [64,80) | 0 | 250.5 | `` (committed blank; dim "This" on [64,80) is dropped as `extra_removed`) |
| 8.853 | prov dim | 5 [80,96) | 10 | 179.5 | `is called the Lumio Vision` |
| 9.997 | **commit** | 5 [80,96) | 11 | 281.9 | `This is called the Lumio Vision` |
| 10.250 | prov dim | 6 [96,112) | 15 | 235.5 | `Nine. It's a sixty five inch` |
| 11.221 | **commit** | 6 [96,112) | 12 | 304.4 | `9. It's a 65 inch` |
| … | … | … | … | … | … |
| 39.608 | prov dim | 29 [464,480) | 12 | 198.1 | `you've ever used an Apple TV` |
| 40.689 | **commit** | 29 [464,480) | 13 | 271.7 | `If you've ever used an Apple TV` |
| 42.033 | **commit** | 30 [480,496) | 9 | 316.9 | `, this comes very close to that` |
| 43.206 | **commit** | 31 [496,512) | 13 | 285.5 | `. You know what? Drop your biggest T` |
| 43.440 | prov dim | 32 [512,528) | 9 | 219.0 | `V problems and I'll tell you` |
| **43.880** | **final** | 34 committed chunks total | 310 | — | committed full text (`final` clears remaining dim; chunk 33 tail handled in finish) |

Observations:
- Committed chunk boundary spacing is 1.28 s on average (tick quantization produces 1.20/1.30 s alternation), and provisional chunk `c+1` is ready on the **same tick** as committed chunk `c`. Because committed runs first, provisional dim update lands ~0.17–0.23 s after the commit on shared ticks.
- Provisional chunk 0 appears **1.40 s before** committed chunk 0 on TV (2.168 vs 3.570). Steady-state visual latency reduction for the same token is the 1.28 s lookahead difference plus processing/tick effects.
- At commit 4 (committed blank), provisional had emitted "This" dim for frames 64–79; the commit drops it (frame < 80) and `extra_removed` counts it. This is the designed correction path (dim can be wrong or extra; committed always wins).
- **Cosmetic splice artifact to expect:** between 3.754 and 4.777 s the bright committed text ends `...brand is fin` while the dim provisional chunk 1 starts `ly fixing...`, so the mixed line reads `...brand is finly fixing...` until commit 1 supplies `...finally...` and drops that dim chunk. Different tokenizations across the committed/provisional chunk boundary can transiently merge a word in the dim boundary; committed text is unaffected (see caveat 8).

---

## 4. Reconciliation and correction frequency (dual streams)

Simulated display state: committed tokens bright; provisional tokens with `frame >= committed_after` dim; on each commit append committed tokens, set `committed_after = emitted_after`, drop dim tokens with `frame < committed_after`, keep the rest; on each provisional update add new tokens only if `frame >= committed_after`; at final clear everything.

| Metric (6 clips, 62 committed chunks) | U24 + M8 | U24 + U8 |
|---|---:|---:|
| Frame grid match committed vs provisional (chunk count, `emitted_before/after`, `core`, `pos_core`) | **6/6 exact** | **6/6 exact** |
| Commits with exact token-piece match (nonempty) | 16 / 59 = 27.1% | 8 / 59 = 13.6% |
| Commits both blank (clean) | 2 | 2 |
| Commits with a dim chunk shown but different pieces (`corrected`) | 36 (58.1% of 62) | 45 (72.6%) |
| Committed nonempty chunk but provisional had no tokens for it (`missing`) | 1 (short clip) | 0 |
| Committed nonempty chunk whose provisional chunk was not emitted before final (`not_ready`, tail after final) | 6 (one or more tail chunks) | 6 |
| Committed blank but dim tokens removed (`extra_removed`) | 1 (TV chunk 4) | 1 |
| All commits clean (exact or blank) | **18/62 = 29.0%** | **10/62 = 16.1%** |
| Any mismatch / correction | **44/62 = 71.0%** | **52/62 = 83.9%** |
| Token edits at commits / committed streaming tokens | 118 / 514 = **0.230** | 113 / 514 = **0.220** |
| Visible-line word edits at commits (normalized full line before vs after commit) | **81 edits; 43/62 commits changed (69.4%)**, mean 1.88 per changed, max 6 | **83 edits; 48/62 commits changed (77.4%)**, mean 1.73, max 6 |
| TV-only commits with visible-line word change | 21 / 34 (34 word edits) | 24 / 34 (38 word edits) |
| Dim token lifetime (display → commit drop), p50 / p95 / mean | **1.066 / 1.360 / 1.037 s** | 1.054 / 1.406 / 1.005 s (max 2.156 from spike) |
| Provisional tokens shown dim in feed phase | 472 (includes 1 extra later removed; short clip + 6 nonempty tail chunks had no dim) | 473 (includes 1 extra; 6 nonempty tail chunks had no dim) |
| Dim tokens cleared at final (no committing chunk had dropped them) | **0** | **0** |
| Reconciliation invariant violations (`dim.frame < committed_after`, non-contiguous commit, etc.) | **0** | **0** |

Interpretation:
- **Every commit replaces the provisional tokens for that 1.28 s chunk with exact U24 tokens**; 29% (M8) / 16% (U8) of commits replace them with identical token pieces, the rest differ. The visible line changes words on ~69% (M8) / 77% (U8) of commits, but this count includes subword/tokenization/spacing quirks (notably "T V" vs "TV" on TV) and many commits change only 1–2 words. Actual provisional error is better read from WER: M8 10.58%, U8 3.65% on the 6-clip set.
- **Dim text is not rewritten while dim**: each provisional chunk is emitted once (append-only TDT within the provisional stream too) and stays unchanged for ~1.05 s p50 until the corresponding committed chunk drops/brightens it. Correction happens only at commit boundaries (or clear on degraded/final).
- **Tail behavior:** provisional finish is not run live; committed `finish()` flushes all remaining tail chunks, which drops all prior dim tokens before `final` (observed `dim_tokens_cleared_at_final = 0` for both configs). 6 committed nonempty tail chunks had no provisional feed chunk shown (`not_ready`); they simply appear bright at final. Provisional WER above uses full provisional text including a post-final provisional finish run solely for measurement.

---

## 5. Intrinsic lag and timing detail

| Metric (pooled tokens, 6 clips) | Baseline committed | Dual M8 committed | Dual M8 provisional (dim) | Dual U8 committed | Dual U8 provisional (dim) |
|---|---:|---:|---:|---:|---:|
| Tokens | 514 | 514 | 472 | 514 | 473 |
| Intrinsic lag (`chunk.audio_ready_s − t_s`) mean / p50 / p95 | 2.283 / 2.406 / 3.126 | 2.283 / 2.406 / 3.126 | **1.198 / 1.206 / 1.766** | 2.283 / 2.406 / 3.126 | **1.185 / 1.206 / 1.766** |
| Wall lag (`event_wall_s − t_s`) mean / p50 / p95 | 2.719 / 2.770 / 3.517¹ | 2.678 / 2.759 / 3.444 | **1.746 / 1.726 / 2.349** | 2.744 / 2.790 / 3.536² | 1.816 / 1.749 / 2.479² |
| Wall overhead (`event_wall_s − audio_ready_s`) mean | 0.437 | 0.395 | 0.548 | 0.462 | 0.631 |
| Max | 4.933 (spike) | 3.555 | 2.507 | 4.625 (spike) | 4.294 (spike) |

¹ Baseline max 4.933 s from TV host spike; clean M8 committed max 3.555 s.  
² U8 includes TV spike; clean would be ~0.1–0.2 s above M8.

- Intrinsic lag improvement is ~1.2 s mean (1.1 s) / 1.36 s p95; wall-clock improvement is ~0.97 s mean (2.72→1.75), ~1.04 s p50 (2.77→1.73), ~1.17 s p95 (3.52→2.35). The wall reduction is slightly less than 1.28 s because provisional dim updates on shared ticks wait behind the committed chunk (~0.17–0.35 s wall overhead) while committed was measured without that wait; committed lag is nevertheless unchanged in text and essentially unchanged in timing (committed-first).
- `wall_overhead` for provisional includes tick alignment (~0.08–0.1 s), commit-first wait on shared ticks (~0.25–0.33 s), and its own ~0.18–0.22 s proc; for committed baseline it is tick alignment + own proc (~0.27–0.32 s).

### 5.1 RTF / compute breakdown

| Run | Audio s | Encoder seconds | Enc RTF | Worker busy RTF³ | Chunk enc ms mean / p50 / p95 / max | Boundary feed ms mean / p50 / p95 / max |
|---|---:|---:|---:|---:|---|---|
| Baseline U24 (raw) | 75.81 | 17.836 | 0.2353 | 0.2637 | 287.7 / 280.7 / 364.1 / 1673.8 | 341.4 / 314.7 / 390.7 / 1712.8 |
| Baseline U24 normal¹ | 75.81 | 16.43 est | 0.2169 | — | 265.0 / — / 342.3 / 401.4 (61 clean) | 312.2 / 314.6 / 382.7 / 427.7 (47 clean) |
| Dual M8 committed | 75.81 | 15.888 | **0.2096** | 0.3945 (both streams) | 256.3 / 268.9 / 320.2 / 338.8 | combined below |
| Dual M8 provisional (feed) | 75.81 | 10.512 | **0.1387** | — | 194.7 / 195.6 / 224.3 / 235.5 | — |
| **Dual M8 combined** | 75.81 | 26.400 | **0.3483** | **0.3945** | commit 0.210 + prov 0.139 | **471.6 / 505.7 / 570.5 / 604.1** (0/54 >1280 ms) |
| Dual U8 committed (raw) | 75.81 | 17.559 | 0.2316 | 0.4286 (both streams) | 283.2 / 288.6 / 344.8 / 1303.2² | combined below |
| Dual U8 provisional raw | 75.81 | 11.561 | 0.1525 | — | 214.1 / 200.8 / 251.3 / 954.2² | — |
| Dual U8 raw total | 75.81 | 29.120 | 0.3841 | 0.4286 | — | 521.1 / 524.7 / 605.6 / 2353.1² (1/54 >1280) |
| Dual U8 normal¹ | 75.81 | 16.522 + 10.807 est | **0.3608** | — | 266.5 / — / 334.7 / 374.8 + 200.1 / — / 235.3 / 333.7 | 486.5 / 520.9 / 596.2 / 660.4 (53 clean) |

³ Worker busy = all feed tick times (mel + Welford + enc + dec + Python) + committed finish; excludes post-final provisional finish. Feed non-encoder overhead measured: committed 1.49 s, provisional 1.31 s over 75.8 s (~1.7–2.0% RTF each, includes mel + Welford + numpy/alloc). Provisional post-final `finish_after_final` encoder cost was ~1.00–1.08 s (0.013–0.014 RTF), skipped in live integration.

**Cadence feasibility:** nominal combined boundary work is ~0.47–0.49 s mean, ~0.57–0.60 s p95, ~0.60–0.66 s max normal — **~45–53% of the 1.28 s budget**, leaving ~0.62–0.68 s headroom. M8 run: 0/54 boundaries over 1.28 s, max backlog 0.605 s (drains during the following no-chunk ticks). Extra encoder RTF +0.139 ≈ 66% of committed encoder time (E ratio 24/40 = 60% plus per-chunk fixed cost). U8 has the same E=24 cost within noise. Rare host contention can push a boundary over 1.28 s (observed even for committed-only baseline); no frames/tokens were lost because ticks were queued and drained, but a single boundary can exceed cadence under external CPU starvation.

**Unpaced cross-check:** unpaced whole-audio runs produced transcripts identical to paced runs for U24 baseline, M8 and U8 on all 6 clips (`check_consistency.py` all True).

---

## 6. Quality and long-clip stability (unpaced; WER/detector unaffected by timing noise)

| Config | Role | WER all 6 | CER all 6 | WER long-5 (excl 2.1 s) | WER clean / other / TV | Flags main 6 | Flags extra 4 | Notes |
|---|---|---:|---:|---:|---|---:|---:|---|
| U24 | committed | 3.28% | 1.46% | 2.64% | 1.96 / 3.39 / 3.66% | 0 | 0 | reference exact commits |
| **M8** | provisional | **10.58%** | 6.55% | **7.55%** | 1.96 / 18.64 / 10.37% | **0** | **0** | empty on 2.10 s clip; TV: "finely fixing", "T V"×2, "Nine", "sixty five", "fifty", "3GB RAM of past 64GB"; extra-long token counts 50/71/72/72 vs U24 51/71/72/71 |
| **U8** | provisional | **3.65%** | 1.60% | **3.02%** | 1.96 / 3.39 / 4.27% | **0** | **1** (clean:1744) | TV: "T V", "past 64GB", "media tech"; short clip works; clean:1744 collapse: 3 zero-speech chunks, 49 vs 72 tokens, WER 33.3%, alert chunk 5 @7.68 s |
| M4 | provisional | 16.06% | 11.14% | 13.21% | 15.69 / 28.81 / 11.59% | 0 | not run | empty on 2.10 s clip; corrupts clean:1746 ("in impelled", "sin for sin"), clean:873 repeats "the me the"; too poor |
| A0 | provisional | **51.82%** | 46.83% | 52.08% | 39.22 / 71.19 / 48.78% | **4** | not run | online `zero_run_2` at clean:0 c2, clean:1746 c4, other:1469 c6, TV c2; TV output hallucinates ("Lumio Vision" etc.). Fallback masks final effective WER (2.19%) but streaming display is unusable; enc RTF only ~0.130 (saves ~0.01–0.02) |

Long-clip notes:
- **TV 43.37 s**: M8 34 chunks, 312 tokens, 0 zero-token speech-active chunks, token rate 7.182 tokens/speech-s (U24 7.136, U8 7.113/309 tokens); M8/U8 both unflagged; WER M8 10.37%, U8 4.27% vs U24 3.66%. M8's errors are mostly word-form substitutions; U8 is closer to reference.
- **Extra long clips (8.9–13.7 s)**: M8 0/4 flagged, 0 zero-speech chunks, healthy token counts and WER 4.2/5.7/2.6/2.5% (U24 0/5.7/0/2.5). U8 flagged clean:1744 at chunk 5 (`zero_run_2`, tokens_cumulative 31, speech_sec 7.68), 3 consecutive speech-active zero-token chunks, 33.3% WER vs M8 2.6% / U24 0%.
- **Detector caveat**: `CollapseDetector` requires ≥3 tokens before `zero_run_2`; M8's empty 2.10 s clip (2 speech-active zero-token chunks) is **not flagged**. Display contract needs zero-token updates surfaced (and can simply show no dim) even without detector alert.
- **Display guard recommendation**: run a separate `CollapseDetector` on the provisional chunks only; on alert clear dim and stop provisional compute for the utterance (committed unaffected). This handles U8's rare long-clip collapse; M8's short-clip blank is benign (no dim shown) but means no early text on short utterances.

---

## 7. Cheaper variants / alternatives

1. **Stale-prefix display decoder on committed frames only — NOT viable for earlier text.**
   - `StatefulParakeetEncoder` keeps only core frames/KV up to `emitted_after`; lookahead outputs and KV are discarded every call (`out[:, :, :core]`, past sliced to `keep = past_len + core`). Committed frames cover audio content only through `emitted_after * 0.08 s` (the end of the just-committed 1.28 s core chunk), while the committed call itself runs once audio up to the chunk start + 3.20 s is available; the next 1.28 s chunk's frames are neither computed nor kept in committed state. Committed TDT already decodes every committed frame immediately (append-only, no internal delay).
   - Therefore any decoder operating only on committed frames can at best rewrite already-committed text (churn) and can never show the next chunk ~1.28 s early. `frost/stream/stale_display.py` (whole-encoder stale-prefix splicing for VAD segments) is a different engine and would need its own encoder session + audio window; it does not reuse committed frames and cannot beat a streaming provisional.
2. **Share committed mel + running Welford with the provisional encoder (recommended cheap optimization).** Both streams consume identical normalized mel (same raw audio, same causal normalizer, same tick order). In this simulation the two sessions each had their own `StreamingLogMel`/`RunningNormalizer`, so measured provisional non-encoder feed overhead was **1.31 s over 75.8 s (~1.7% RTF)**; sharing committed `mel_norm` removes the provisional frontend/Welford (~0.9–1.3 s total, small ~0.012–0.017 RTF saving) and guarantees identical input. Dominant extra cost is the provisional encoder itself (+0.139 RTF), which is inherent to a second graph evaluation.
3. **Skip provisional finish at stop (recommended).** Live integration should not run `provisional_encoder.finish()`; committed finish flushes tail and clears dim. Saves ~1.0–1.08 s encoder work per 76 s batch (~0.013–0.014 RTF, 1–2 tail chunks per clip) and avoids dim updates after final.
4. **Stop provisional on provisional detector alert / committed collapse alert (recommended).** Provisional collapse → clear dim, stop provisional work for utterance; committed collapse alert (online) guarantees whole-file `final_replace` at stop, so provisional display is moot and further provisional compute can be skipped. Rare path; saves CPU and avoids showing bad dim text.
5. **Run provisional on latest audio window with shared session / different Q — rejected.**
   - The stateful encoder needs all prior KV/conv/mel state to emit the next chunk; a stateless "latest window" decode cannot share the Q=16 core graph session and would require re-encoding prefixes (likely ≥ current cost, or a second graph/session).
   - Q=8 would require a separately built graph (`lookahead_q=8`) and separate ORT session, violating "one encoder session", and prior sweep Q8U8 was worse (12.36/11.20 WER, enc RTF 0.27–0.29 vs U24 ~0.22).
   - A=0 (M0/A0) saves only ~0.01–0.02 RTF vs A=8 (0.130 vs 0.139) but 51.8% WER, 4/6 flagged; M4 16.1% WER; both not worth the small extra 0.64 s first-text gain.
6. **Reuse provisional lookahead frame outputs as a speculative ultra-tail (untested, not recommended without eval).** Each provisional M8/U8 call already computes `E=24` outputs but keeps only core 16; the extra 8 frames (~0.64 s) are discarded. Decoding them could show fresher dim text at zero extra encoder cost, but M8 masks lookahead keys so those hidden states see no lookahead self-attention and are likely noisy; needs a separate quality/stability study before consideration.

---

## 8. Integration contract (proposed; no repo files edited)

### 8.1 `frost/stream/stateful_encoder.py`

**New presets (separate from committed `STREAM_CONFIGS`):**
```python
PROVISIONAL_CONFIGS = {
    "M8": StreamConfig("M8", core_q=16, lookahead=8, left_cache=128, cache_window=128,
                       mask_mode="chunk_full", hide_lookahead_keys=True,
                       notes="display-only provisional stream (masked lookahead keys)"),
    "U8": StreamConfig("U8", core_q=16, lookahead=8, left_cache=128, cache_window=128,
                       mask_mode="chunk_full", hide_lookahead_keys=False,
                       notes="display-only provisional stream (visible lookahead keys)"),
}
DEFAULT_PROVISIONAL_CONFIG = "M8"

def get_provisional_config(config=None) -> StreamConfig: ...
```
- Keep committed `STREAM_CONFIGS` and `/api/start` committed-config validation (`U24` only) unchanged. Mark these presets `experimental=True` or in notes as display-only / never commit. `StatefulParakeetEncoder`'s `lookahead < MIN_SAFE_LOOKAHEAD` warning should be recorded/suppressed only for the provisional encoder construction.

**`StatefulParakeetSession.__init__` new keyword-only options:**
```python
StatefulParakeetSession(
    encoder, tdt, *,
    normalizer=DEFAULT_NORMALIZER,
    on_chunk=None,
    provisional_enabled: bool = False,
    provisional_config: Union[str, StreamConfig, None] = None,
    on_provisional_chunk: Optional[Callable[[ChunkResult], None]] = None,
)
```
- **Default `provisional_enabled=False`**: exact existing path, zero extra objects/calls/allocations; all existing tests/behavior unchanged.
- `provisional_enabled=True`:
  - Resolve `cfg = get_provisional_config(provisional_config or DEFAULT_PROVISIONAL_CONFIG)`. Validate `cfg.core_q == encoder.core_q` (same graph/ORT session), `cfg.mask_mode == "chunk_full"`, and that `tdt` was a `TDTDecoder` (`self._tdt_decoder is not None`; needed for a second `IncrementalTDT`). Raise `ValueError` on violation.
  - Build `self.provisional_encoder = StatefulParakeetEncoder(encoder.session, core_q=cfg.core_q, lookahead=cfg.lookahead, left_cache=cfg.left_cache, cache_window=cfg.cache_window, mask_mode=cfg.mask_mode, hide_lookahead_keys=cfg.hide_lookahead_keys)`. **Reuses `encoder.session`**; no new ORT session. Build `self._provisional_tdt = IncrementalTDT(self._tdt_decoder)` and `self.provisional_detector = CollapseDetector()`.
  - **No duplicate mel/normalizer**: provisional encoder receives the same `mel_norm` array that committed `_process_raw` computed (read-only; committed runs first). Requires `self.normalizer.causal`; if normalizer is non-causal (`UtteranceNormalizer`) or mode is `feed_mel`, provisional is inert (`provisional_active=False`, no provisional work).
  - Feed order inside each causal `feed_audio` call: (1) committed `self.encoder.feed_mel(mel_norm)` + `_decode_chunks(...)`; (2) if active, `self.provisional_encoder.feed_mel(mel_norm)` + decode via provisional `IncrementalTDT`, attach per-chunk `tokens/dec_s/raw_mel_max/speech_active/tokens_cumulative/joiner` exactly like committed `_decode_chunks`, update provisional detector only. Committed detector/fallback never see provisional chunks.
  - If provisional detector fires (`provisional_detector.update` or eventually `finish` belt is not run because no provisional finish): set `provisional_collapse_alert`, `provisional_aborted=True`; optionally stop feeding `provisional_encoder` for the rest of the utterance. **Never** affect committed `CollapseDetector` or whole-file fallback.
  - `finish()`: set an internal `_finishing=True` flag first; run existing committed flush/tail/detector/fallback exactly as today; **do not call `provisional_encoder.finish()`** and **do not feed provisional during finish** (the committed `raw_tail` flush inside `finish()` calls `_process_raw`, so `_process_raw`/`_feed_normalized` must skip the provisional branch when `_finishing` is set); no provisional chunks are returned from `finish()`. This keeps final/fallback timing and text untouched and avoids dim updates after final.
  - `reset()`: reset provisional encoder, provisional `IncrementalTDT`, provisional detector, provisional chunk/token/alert/abort flags.
- **New `StepResult` fields** (appended with defaults, existing fields incl. `provisional_text` untouched):
  - `provisional_chunks: list[ChunkResult] = []`
  - `provisional_tokens: list[TokenEvent] = []`
  - `provisional_alert: Optional[dict] = None`
- **New session properties/methods** (names keep existing `provisional_text` semantics = committed streaming old text intact):
  - `provisional_active: bool` (enabled, causal, audio mode, not aborted, not finished)
  - `provisional_config: Optional[StreamConfig]`
  - `provisional_chunks: list[ChunkResult]` (all emitted feed chunks this utterance)
  - `provisional_tokens: list[TokenEvent]` (all emitted feed tokens; same `frame` grid as committed, Q=16)
  - `provisional_stream_text: str` (TDT text of emitted provisional tokens, debug/stats)
  - `provisional_collapse_flagged: bool`, `provisional_collapse_alert: Optional[dict]`, `provisional_aborted: bool`
- **Invariants guaranteed by session:**
  1. Committed code path and objects (`self.encoder`, `self.tdt`, `self.normalizer`, `self.detector`, `self._tdt_decoder`) are unchanged; provisional reads `mel_norm` only after committed consumed it.
  2. Provisional uses same Q=16 core grid: chunk `c` in both streams has identical `emitted_before`, `emitted_after`, `core`, `pos_core` (tail chunks too); provisional token frames are global encoder frame indices identical to committed's frame coordinates.
  3. Provisional tokens are append-only within the provisional stream; `provisional_enabled=False` produces byte-identical committed outputs/events.

### 8.2 `experiments/stateful_live_server.py`

**`/api/start` request (backward-compatible additions):**
```json
{"config": "U24", "normalizer": "running",
 "provisional": true, "provisional_config": "M8"}
```
- Defaults: `"provisional": true` (display dim tail enabled by default for **both microphone and file playback**), `"provisional_config": "M8"`. Allowed provisional configs: `"M8"`, `"U8"`. Unknown config or non-bool `provisional` → 400.
- Committed `config` validation unchanged (only `U24`; experimental U16 etc. still rejected).
- If `normalizer != "running"`: provisional is auto-disabled (`active=false, reason="non_causal_normalizer"`); parity behavior unchanged.
- Response & `started` event add:
```json
"provisional": {"requested": true, "enabled": true, "config": "M8", "active": true, "reason": null}
```
- `LiveSession` stores `provisional_enabled`, `provisional_config`; worker creates **one** `StatefulParakeetSession(encoder, ENGINE["tdt"], normalizer=..., provisional_enabled=..., provisional_config=...)`. Same single ORT encoder session, same worker thread; no new sessions/threads.

**Worker scheduling per 100 ms quantum (priority order retained):**
```python
res = sess.feed_audio(x[a:a+1600], SAMPLE_RATE)
# 1) committed chunks first — exact existing _emit_chunks/commit events
for ch in res.chunks:
    self._emit_commit(ch, ...)                 # exact same payload/order as today
    self._committed_after = max(self._committed_after, ch.emitted_after)
    self._dim_tokens = [t for t in self._dim_tokens if t.frame >= self._committed_after]
# 2) provisional updates from the same feed step
if sess.provisional_active or res.provisional_chunks:
    for ch in res.provisional_chunks:
        if res.provisional_alert is not None or sess.provisional_aborted:
            self._dim_tokens = []
            self._emit_provisional_update(ch, tokens=[], degraded=True, alert=res.provisional_alert, ...)
            break   # session aborts future provisional work; no more dim updates this utterance
        new = [t for t in ch.tokens if t.frame >= self._committed_after]
        self._dim_tokens.extend(new)
        self._emit_provisional_update(ch, tokens=new, degraded=False, alert=None, ...)
```
- Server keeps `self._dim_tokens` only to compute the convenience `text` field and exact `tokens` delta; UI also reconciles by frames. Zero-token provisional chunks still emit an update (`tokens: []`, `zero_token: true`, `text` = current dim tail) so clients can observe empty provisional chunks.
- On committed online `collapse_alert` (optional optimization): provisional display is guaranteed to be replaced by `final_replace`; set provisional aborted/clear dim (emit one degraded update `alert={"reason":"committed_collapse", ...}` or simply stop updates; final_replace clears UI dim) and skip remaining provisional compute.

**New SSE event: `provisional_update`**
```json
{
  "type": "provisional_update",
  "utterance_id": "a1b2c3d4e5f6",
  "provisional_config": "M8",
  "chunk": 18,
  "frames": [288, 304],
  "core": 16,
  "T_new": 24,
  "committed_after_frames": 288,
  "tokens": [
    {"index": 170, "frame": 288, "piece": "▁the", "t_s": 23.12, "lag_s": 1.84, "chunk": 18}
  ],
  "n_tokens": 8,
  "zero_token": false,
  "delta_text": "the ...",
  "text": "the dim tail after applying this update",
  "degraded": false,
  "alert": null,
  "audio_ready_s": 24.96,
  "audio_s": 25.20,
  "wall_s": 25.12,
  "enc_ms": 196.2,
  "dec_ms": 4.8,
  "lag_s": 0.80,
  "intrinsic_lag_s": 0.64
}
```
Exact field semantics:
- `frames`: half-open core encoder frame range `[emitted_before, emitted_after)` of this provisional chunk. Must equal committed chunk `chunk` frame range.
- `committed_after_frames`: current bright frame boundary after any commits emitted earlier in this same feed step.
- `tokens`: **delta** provisional tokens emitted by this chunk and still dim (`frame >= committed_after_frames`), with existing per-token `lag_s = max(0, chunk.audio_ready_s − t.t_s)` (intrinsic, same formula as `commit` tokens). Empty list for zero-token / degraded update.
- `delta_text`: pieces of `tokens` joined, `▁`→space, stripped (this chunk only).
- `text`: **ready-to-render dim tail after this update** = all visible dim tokens (`frame >= committed_after_frames`, including any kept dim tokens from previous provisional chunks) joined, `▁`→space, stripped. Empty on degraded. Clients that maintain `tokens` should derive dim text from tokens for exact spacing; `text` is the contract convenience field required by `{text, frames range, lag}`.
- `lag_s`: event wall-clock lag of this chunk's newest core frame = `max(0, wall_s − emitted_after * 0.08)`. `intrinsic_lag_s` = `max(0, audio_ready_s − emitted_after * 0.08)`. (Per-token wall lag could also be added as `lag_wall_s = max(0, wall_s − t_s)`; committed events unchanged.)
- `degraded`/`alert`: on provisional detector alert, one update with `tokens: []`, `delta_text: ""`, `text: ""`, `degraded: true`, `alert: {...}`; session aborts further provisional updates for the utterance.
- Multiple provisional chunks in one feed step (not expected at 100 ms ticks) emit one event each in chunk order, each with updated `text`.
- **No `provisional_update` after `final`/`final_replace`/`done`**.

**`commit` events:** unchanged payload, fields, and ordering. Emitted **before** any `provisional_update` from the same 100 ms feed step. UI drops dim tokens with `frame < emitted_after` using existing `commit.emitted_after`.

**`finish()` / `final` / `final_replace`:**
1. Worker calls `fin = sess.finish()` (committed tail + committed detector belt + whole-file fallback if committed-flagged; provisional finish NOT run).
2. Emit any tail `commit` events from `fin.chunks` exactly as today.
3. If `fin.replaced_provisional` (committed collapse fallback): emit existing `final_replace` event unchanged (`text`, `raw`, `text_source:"fallback_whole"`, `replaced_commits`, `replaced_tokens`, `provisional_text`, `alert`, `fallback_elapsed_s`, stats) — UI clears dim and replaces entire utterance bubble.
4. Else emit existing `final` event unchanged (`text`, `raw`, `tokens`, `stats`) — UI clears dim and shows bright final.
5. Append optional `provisional_stats` (or `stats["provisional"]`) to `final`/`final_replace`: config, feed chunks, displayed tokens, aborted/degraded/alert, feed enc_s/enc_rtf, chunk_ms mean/p95. Do not alter any existing `final`/`final_replace`/`stats` fields; committed text/tokens remain exact.
6. After `final`/`final_replace`, server clears dim state; no further provisional events. `done` closes as today.

### 8.3 Browser UI (embedded page in `stateful_live_server.py`)

- **State:** `brightRaw` (concatenated committed token pieces), `dimTokens` (provisional token objects with `frame`), `committedAfterFrames`, `provisionalInfo`; `dimRaw` = `dimTokens.map(t=>t.piece).join("")`. Optional UI controls: checkbox `provisional` default checked; select `M8` (default) / `U8`; both passed in `openSession()` for microphone and file (`playFile` uses same `openSession()`, so **no file disabling**).
- **DOM:** `#caps` contains `<span id="bright"></span><span id="dim" class="dim"></span>`; CSS `#caps { white-space: pre-wrap; }`, `.dim { color:#7d8b99; }` (dim gray-blue on dark `#161d25`; tune opacity/color for contrast if desired; keep bright default `#e6edf3`). Placeholder via `#caps.empty::before`; toggle `.empty` when both raw strings empty. Status line shows `provisional: M8 (dim)` or `provisional off/degraded`.
- **Render:** `bright.textContent = brightRaw.replace(/\u2581/g," ")`; `dim.textContent = dimRaw.replace(/\u2581/g," ")`; do **not** trim each span separately (leading/trailing boundary spaces come from `▁` in token pieces; `pre-wrap` preserves them). Optionally use `textContent` on the two spans only (no HTML injection).
- **Event handlers:**
  - `started`: save `m.provisional`; status.
  - `commit`: existing token log + `brightRaw += t.piece` for each token; `committedAfterFrames = Math.max(committedAfterFrames, m.emitted_after)`; `dimTokens = dimTokens.filter(t => t.frame >= m.emitted_after)`; render. Committed text never reads provisional tokens.
  - `provisional_update`: `committedAfterFrames = Math.max(committedAfterFrames, m.committed_after_frames ?? committedAfterFrames)`; `dimTokens = dimTokens.filter(t => t.frame >= committedAfterFrames)`; if `m.degraded` or `m.alert`: `dimTokens = []` and show degraded note (server stops sending); else append `(m.tokens || []).filter(t => t.frame >= committedAfterFrames)`; render. Optional sanity: ignore duplicate token indices if reconnect.
  - `final`: `brightRaw = m.raw || (m.tokens ? m.tokens.map(t=>t.piece).join("") : (m.text || ""))`; `dimTokens = []`; render bright only; existing status.
  - `final_replace`: existing replacement behavior (replace bubble/text, `.replaced`, clear token log/add fallback note); `dimTokens = []`; render bright/fallback only.
  - `error`/`done`: clear `dimTokens` (on error keep bright committed so far); existing cleanup.
- **Result:** bright text = exact committed stream; dim text = provisional tokens beyond committed frame boundary only; every commit removes overlapped dim tokens; final/final_replace clear dim. File playback behaves exactly like mic.

### 8.4 Zero-effect / acceptance tests (to run after integration)

1. **Committed exactness:** for the 6 main clips (and mic/file smoke), run `/api/start` with `provisional:false` and `provisional:true` (M8 and U8); assert identical `commit` event sequence (chunk ids, `emitted_before/after/core/T_new`, tokens/frames/pieces), identical `final.text`/`raw`/token list, and identical `final_replace` behavior/stats for any committed collapse. Simulation already verified this 6/6 for both M8/U8 + smoke; unpaced == paced.
2. **Grid/reconciliation invariants:** per utterance `len(provisional_chunks feed) == len(committed chunks) - tail_after_final`; committed chunk `c` and provisional chunk `c` same `(emitted_before, emitted_after, core, pos_core)`; every dim token frame in its chunk range; after each commit no dim token `frame < emitted_after`; after `final`/`final_replace` dim empty; no `provisional_update` after final; `degraded` update clears dim and stops updates.
3. **Cadence guard:** log combined per-boundary tick ms; p95 < 1.28 s (measured 0.57 s M8 / 0.60 s U8 normal). Optional safety: if worker audio queue backlog exceeds e.g. 0.6–1.0 s, abort provisional for the utterance and clear dim so committed stream keeps priority; never skip committed work.

---

## 9. Caveats / limitations

1. **Small evaluation set**: 5 Libri + TV 43.4 s (274 normalized words). WER ordering M8 vs U8 flips vs the larger prior sweep (M8 5.00/5.77 vs U8 7.54/7.41 on 60+30). Here U8 is better (3.65% vs 10.58%) only because of M8's blank 2.10 s clip and ~6 extra TV word-form errors. Treat config choice as a trade-off: M8 validated better + longer-clip stable here; U8 cleaner text here + 1 detected long-clip collapse.
2. **100 ms tick quantization and committed-first priority**: observed first text 2.16–2.20 s / committed 3.53–3.60 s vs continuous theoretical ~2.10–2.13 / ~3.45–3.48 s. Visual lag includes ~0.08–0.1 s tick + ~0.17–0.35 s commit-first wait on shared ticks. If provisional-first were used, dim tail updates would be ~0.17–0.25 s earlier but committed commits would land ~0.18–0.25 s later on every shared boundary; we retained committed-first for zero impact on committed latency/text.
3. **Host contention**: two large ORT/tick spikes appeared even under lock (baseline one 1674 ms chunk; U8 one 1303+954 ms tick); unpaced quality timings were noisier and excluded from timing conclusions. Normal combined boundary p95 0.57–0.60 s leaves ~0.68 s headroom, but a single CPU stall can exceed 1.28 s; no tokens/frames lost because ticks queued/drained, committed text stayed exact.
4. **M8 short-clip blank** (2.10 s): emitted 0 tokens in both provisional chunks, not flagged by `CollapseDetector` (min prior tokens 3); dim simply never appears and committed text arrives at final. Zero-token `provisional_update` events should still be emitted for observability; UI handles empty dim.
5. **U8 collapse** (extra-long `test-clean:1744`, 12.45 s): flagged online at chunk 5 (`zero_run_2`), 3 consecutive speech-active zero-token chunks, WER 33.3%. With provisional detector guard, dim is cleared/stopped at alert; before alert some corrupted dim text may have appeared and is replaced by bright commits. M8 showed no such collapse in 10 clips (incl. 43 s TV).
6. **A0/M4** not viable display configs: A0 51.8% streaming WER, 4/6 flagged (its committed fallback final WER 2.19% masks the streaming failure; display would be terrible/churny); M4 16.1% WER, blank short clip. They save little encoder RTF.
7. **Provisional WER definition**: measured on full provisional streaming text after a post-final `provisional_encoder.finish()` run (for measurement only; not run live); live display only shows feed-phase provisional chunks, so the last 1–2 tail chunks never appear dim and go straight to bright final commits (6 `not_ready` commits). Provisional WER is display-only quality; committed text is always exact U24 (or whole-file fallback on committed collapse).
8. **Correction metrics sensitivity and token-boundary splicing**: token-level exact match is sensitive to sentencepiece tokenization; visible-line word edits include spacing/tokenization artifacts ("T V" vs "TV", punctuation stripped, numbers as words) and transient cross-stream word merges when committed and provisional chunks split a word at different points (TV 3.75–4.78 s: bright `...fin` + dim `ly...` renders `finly` until the next commit fixes it). Use WER and dim lifetime for product judgment; use reconciliation counts for correctness of the drop/keep contract. The transient splice is cosmetic and only in dim text; optionally insert a subtle boundary marker or style the dim span distinctly.
9. **Memory/disk**: one ORT session shared (no extra 650 MB graph), encoder built in memory; disk use temp artifacts ~3.3 MB. Two per-stream KV/conv/mel states add only tens of MB (per-stream KV ≤ 24 layers × 2 × 8 × 128 × 128 × 4 B ≈ 25 MB + small conv/mel). Actual process RSS not recorded separately in this simulation.
10. **Non-causal `utterance` normalizer**: provisional display is meaningless there (session buffers everything until finish); contract auto-disables provisional for `normalizer="utterance"` (parity-only path unchanged).

---

## 10. Artifacts and reproduction

All under `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\provisional_display\`:

| File | Contents |
|---|---|
| `provisional_sim.py` | Simulation: `--stage smoke|main|quality`; shared ORT encoder session; realtime pacing; unpaced eval; lock/heartbeat |
| `run_smoke.log`, `smoke_raw.json` | 2.10 s smoke: baseline vs dual M8 vs dual U8, committed equality |
| `run_main.log`, `main_console.log`, `main_raw.json` | Realtime-paced raw traces: all ticks/chunk events/tokens/reconciliation inputs for baseline, dual M8, dual U8 |
| `run_quality.log`, `quality_console.log`, `quality_raw.json` | Unpaced WER/stability/detector for U24/M8/U8/M4/A0 on main set + extra-long U24/M8/U8 |
| `analyze_provisional.py`, `analysis_main.json`, `analysis_quality.json` | Full metrics: lags, first text, reconciliation/corrections, RTF/chunk stats, WER/collapse summaries |
| `build_summary.py`, `provisional_display_summary.json` | Compact JSON with table rows, per-utt summaries, clean/normal timing, quality/stability |
| `calc_overhead.py`, `calc_tables2.py`, `check_consistency.py`, `print_timeline.py` | Helper checks/derivations (overhead, clean estimates, unpaced==paced, TV trace) |
| `probe_data.py` | Libri/TV duration/word-count probe for data selection |

**Reproduce** (needs free memory/disk, `heavy_eval.lock` will wait for other holders):
```powershell
python "$env:LOCALAPPDATA\Temp\opencode\provisional_display\provisional_sim.py" --stage smoke
python "$env:LOCALAPPDATA\Temp\opencode\provisional_display\provisional_sim.py" --stage main
python "$env:LOCALAPPDATA\Temp\opencode\provisional_display\provisional_sim.py" --stage quality
python "$env:LOCALAPPDATA\Temp\opencode\provisional_display\analyze_provisional.py" *> analysis_console.txt
python "$env:LOCALAPPDATA\Temp\opencode\provisional_display\build_summary.py"
```
