# Long-utterance streaming truncations & long-audio cost — root cause + runner-side fix

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Generated 2026-12-17 18:58 — temp-only artifacts in `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\stateful_fix` (no repo edits; combined `lookahead_q=16` graph built as in-memory bytes only; one encoder ORT session at a time; shared `heavy_eval.lock` held with heartbeat around every build/eval; threads=2, arena on; `frost.wer` marks-kept; incremental greedy TDT). Dynamic-DQL unless labelled static.

## TL;DR

- **Truncations are NOT one bug and NOT tail/DQL-only.** They are greedy-TDT blank-run collapses (zero-token chunks) triggered when streaming-encoder features deviate on some long clips. Three distinct, reproducible triggers on the 5 known failures: (1) **U24 `L=32` left-attention window too short** (idx1008: frames identical L32 vs L64 through chunk 2, first differ chunk 3 when cache_len=48>32 drops the first 16 cached frames; tokens stop from chunk 4; L=64/128 recover 69 tokens, WER 72.1→2.3%); (2) **U16 `A=16` lookahead too short** (1533/1701/567/1029 fail at L=32/64/128/**unlimited**; A=20 recovers all four: WER 91.7→0, 66.7→0, 33.3→0, 45.8→16.7% = normal 4-word error, full transcripts); (3) **dynamic-DQL per-call quantization noise is a contributing trigger** (TV-calibrated static DQL alone rescues U24 1008 at L=32 and U16 1533, but NOT U16 1701/567/1029 and does not change TV WER at L=32; static DQL is not needed once the runner fix is used).
- **Long-audio cost is KV-cache growth** (attention scores still computed over full cached `T_total` even though mask L hides old keys). Runner-side KV slicing to the last `W=L` frames (pass `cache_len=past_len`, rebuild mask/T_total; relative positions preserved) is transcript-identical on tested clips (frame maxabs ≤0.04–0.057 from float/DQL reduction order) and cuts TV U24 chunk time 423→278 ms (L32) / 363→275 ms (L64), enc RTF 0.33–0.36→0.215–0.218. Slicing does NOT fix truncations.
- **Minimal fix = runner-only: `L=128` chunk_full mask + KV slice to last 128 frames + A=24 (U24)** (no graph/weight/calibration change). `L=64`+slice64 also fixes the 180-set failures and is faster, but it (and full-cache L=64) triggers a NEW TDT collapse on 60+30 clean idx 258 (16.0 s; WER 0→65.2%), so L=128 is recommended: it fixes idx258 + all 5 known failing clips and every required re-eval: **Libri 180 U24 clean 3.80/2.23 → 2.46/0.96, other 4.06/2.03 → 3.31/1.54 WER/CER**, 0 truncations; 60+30 U24 clean 2.63/1.10 unchanged, other 2.97/0.98 → 3.13/1.08 (+1 word edit); TV 3.66/1.00 unchanged; Monsoon6 6.38/2.43 unchanged.
- **Residual fragility (honest):** no fixed streaming config is 100% collapse-free. An out-of-set long clip (test-clean row 1455, 21.25 s) collapses under L128 slice128 A24 (39 tokens, WER 63.3%; fresh-state tail decode gives 0 tokens → encoder-frame OOD, not predictor loop), while L32/L64/static-L64 pass it; A=28 rescues 1455 but re-breaks idx1008; a blank-run predictor-reset guard (8-frame threshold) rescues idx1008-L32 and U16-1533 but not 1455/258/1701 and degrades 1029. More work (e.g., collapse detector + fallback re-decode, or model-level fix of chunk boundary error) is needed for full robustness.

## 1. Root-cause diagnostics

### 1.1 Where and how the 5 known failures truncate (default dynamic DQL, original runner)

Streamed encoder frames vs whole single-shot: per-frame cosine is **not** a clean failure metric — even good clips have low frame cosine because chunk_full L-window attention differs from whole full attention while transcripts match (control idx0: U24 cos mean 0.919/min 0.241, U16 0.727/0.105; both transcripts exact). Instead, token-stop timeline + controlled L/A/DQL/slice comparisons isolate the triggers. Onset is mid-utterance everywhere (not tail).

| Clip (test-clean row) | cfg | dur s | T frames / chunks | default chunk_tokens | first zero-token chunk | failure location |
|---|---|---|---|---|---|---|
| idx 1008 | U24 | 15.06 | 189 / 12 | [6, 7, 8, 2, 0, 0, 0, 0, 0, 0, 0, 0] | 4 | mid (chunk 4/12) |
| idx 1533 | U16 | 10.25 | 129 / 9 | [5, 0, 0, 0, 0, 0, 0, 0, 0] | 1 | mid (chunk 1/9) |
| idx 1701 | U16 | 10.89 | 137 / 9 | [4, 6, 5, 1, 0, 0, 0, 0, 0] | 4 | mid (chunk 4/9) |
| idx 567 | U16 | 20.00 | 251 / 16 | [5, 9, 7, 0, 0, 0, 0, 4, 8, 9, 8, 6, 7, 9, 8, 5] | 3 | mid (chunk 3/16) |
| idx 1029 | U16 | 10.81 | 136 / 9 | [5, 8, 0, 0, 0, 1, 6, 8, 1] | 2 | mid (chunk 2/9) |

Incremental greedy TDT == batch greedy TDT on the same streamed frames (10/10 earlier diag_trunc cases) while matched whole single-shot recovers the full transcript, so the trigger is the streamed encoder frame sequence.

### 1.2 H2 — left-window mask L=32 too short (U24 idx1008, U16 idx567)

- `P1` (U24 idx1008): streamed frames with L=32 vs L=64 are **bit-identical in chunks 0–2** (maxabs 0.0); first difference at **chunk 3** (maxabs 0.168) — exactly when cache_len=48 > L=32 and the mask drops the first 16 cached frames (1.28 s). L=32 emits [6,7,8,2,0,0,0,0,0,0,0,0] tokens (23 tokens, WER 72.09%); L=64/128/unlimited all emit 69 tokens, WER 2.33% (same chunk_tokens [6,7,8,2,5,4,8,10,6,4,6,3]). L=128 vs L=64 first differ at chunk 5 (maxabs 0.047) without changing the transcript.
- H2 sweep on the 5 failing clips (dynamic DQL, original runner; tokens / WER %):

| Clip | cfg | L=32 | L=64 | L=128 | L=unlimited (-1) |
|---|---|---|---|---|---|
| idx 1008 | U24 | 23 tok / 72.1% | 69 tok / 2.3% | 69 tok / 2.3% | 69 tok / 2.3% |
| idx 1533 | U16 | 5 tok / 91.7% | 5 tok / 91.7% | 5 tok / 91.7% | 5 tok / 91.7% |
| idx 1701 | U16 | 16 tok / 66.7% | 16 tok / 66.7% | 16 tok / 66.7% | 16 tok / 66.7% |
| idx 567 | U16 | 85 tok / 33.3% | 104 tok / 11.8% | 104 tok / 11.8% | 104 tok / 11.8% |
| idx 1029 | U16 | 29 tok / 45.8% | 28 tok / 50.0% | 28 tok / 50.0% | 28 tok / 50.0% |

- TV U24 mask-L sweep (`diag_context` P3, dynamic, unsliced): L=32 318 tok **3.66/1.00%**; L=64 316 tok **3.66/1.00%**; L=128 314 tok **3.66/1.00%**; L=-1 (unlimited) 300 tok **6.71/1.38%** (worse — unlimited left context is not desirable on TV).

### 1.3 U16 lookahead A=16 is the second trigger (idx 1533/1701/567/1029)

Dynamic DQL, tokens / WER % for lookahead A ∈ {16,20,24} × L ∈ {32,64,unlimited}; control idx1247 unchanged (WER 3.1% all):

| Clip | L | A=16 | A=20 | A=24 |
|---|---|---|---|---|
| idx 1533 | 32 | 5 tok / 91.7% | 46 tok / 0.0% | 46 tok / 0.0% |
| idx 1533 | 64 | 5 tok / 91.7% | 46 tok / 0.0% | 46 tok / 0.0% |
| idx 1533 | -1 | 5 tok / 91.7% | 46 tok / 0.0% | 46 tok / 0.0% |
| idx 1701 | 32 | 16 tok / 66.7% | 58 tok / 0.0% | 58 tok / 0.0% |
| idx 1701 | 64 | 16 tok / 66.7% | 57 tok / 0.0% | 58 tok / 0.0% |
| idx 1701 | -1 | 16 tok / 66.7% | 57 tok / 0.0% | 58 tok / 0.0% |
| idx 567 | 32 | 85 tok / 33.3% | 117 tok / 0.0% | 117 tok / 0.0% |
| idx 567 | 64 | 104 tok / 11.8% | 117 tok / 0.0% | 117 tok / 0.0% |
| idx 567 | -1 | 104 tok / 11.8% | 117 tok / 0.0% | 117 tok / 0.0% |
| idx 1029 | 32 | 29 tok / 45.8% | 64 tok / 16.7% | 64 tok / 16.7% |
| idx 1029 | 64 | 28 tok / 50.0% | 64 tok / 16.7% | 64 tok / 16.7% |
| idx 1029 | -1 | 28 tok / 50.0% | 64 tok / 16.7% | 64 tok / 16.7% |

- U16 (A=16) failures on 1533/1701/567/1029 persist at **every L including unlimited**, so they are not left-window bugs. Raising A by 4 frames (0.32 s) to A=20 recovers all four (1533 91.7→0.0%, 1701 66.7→0.0%, 567 33.3→0.0% at L=32/64/-1; 1029 45.8/50.0→16.7% = full 64 tokens, residual 4-word model error). A=24 behaves like A=20 (U24). For idx258 (the new L=64 casualty) A=28 recovers it (100 tok, 0.0%).

### 1.4 H1 — dynamic-DQL per-chunk drift: contributing trigger, not sufficient root cause

TV-calibrated static DQL (`DQL_TV_CALIB` = `dql_static/calib_tv.json`, read-only, applied in memory by `combined_lib.build_bytes(static_calib=..., lookahead_q=16)`), original runner (L=32, unsliced):

| Case | dynamic DQL tokens / WER % | static DQL tokens / WER % | effect |
|---|---|---|---|
| U24 idx 1008 | 23 / 72.1% | 69 / 2.3% | RECOVERED |
| U16 idx 1533 | 5 / 91.7% | 46 / 0.0% | RECOVERED |
| U16 idx 1701 | 16 / 66.7% | 16 / 66.7% | unchanged |
| U16 idx 567 | 85 / 33.3% | 51 / 62.7% | worse |
| U16 idx 1029 | 29 / 45.8% | 29 / 45.8% | unchanged |
| TV U24 | L32 dynamic 318 / 3.66% | 318 / 3.66% | unchanged WER; enc RTF 0.3007 (unsliced) |
| TV U16 | L32 dynamic 315 / 6.10% | 318 / 6.10% | unchanged WER |

- Static DQL removes per-call quantization scale drift and rescues U24 1008 (L=32: 72.1→2.3%) and U16 1533 (91.7→0.0%), and later static checks show it also rescues L64 on idx258 (0.0%). But static DQL alone does **not** fix U16 1701 (still 66.7%), 1029 (45.8%) and makes 567 worse (33.3→62.7%); even with static DQL U16 A=16 L=128 still fails 1701/567/1029. Static-DQL full matrix with slicing (`static_fix.json`): U24 L128 slice128 passes all five + 258; **TV improves to 2.44/0.88%** with L128 slice128 (TV static L64 s64 = 3.66%), but Monsoon6 degrades to **7.45/3.04%** (known TV-calibration transfer: 'No experience'→'No expedient'). → Static DQL is optional, needs the 223-node static patch + calibration file, and is NOT required for the runner fix.

### 1.5 H3 — KV cache growth: long-audio COST cause; slicing is transcript-identical and speeds TV to short-clip RTF

Runner-side slice: keep only the last `W` KV frames (`W=L=32` or 64), pass `cache_len = past_len` to the graph, rebuild `attn_mask` / `T_total`; relative query–key distances are preserved because `pos_enc` slices a fixed symmetric table centered at 5000 (`Sub/Add` with `T_total`).

| Check | full cache | sliced | frames sliced-vs-full | transcript |
|---|---|---|---|---|
| idx1247 U24 L=32 (10 chunks) | 74 tok / 3.12% | 74 tok / 3.12% | chunks 0–5 maxabs 0.0; chunks 6–9 ≤0.04 (cos min 0.98837) | equal=True |
| idx1008 U24 L=64 | 69 tok / 2.33% | 69 tok / 2.33% | maxabs ≤0.04 (cos min 0.98948) | equal=True |
| idx1247_U24_L32 (static DQL) | 74 tok / 3.12% | 74 tok / 3.12% | maxabs ≤0.057374 (cos min 0.994585) | equal=True |
| idx1247_U24_L128 (static DQL) | 74 tok / 3.12% | 74 tok / 3.12% | maxabs ≤0.03935 (cos min 0.994806) | equal=True |

Frame differences are not zero (~0.04–0.057 maxabs, cos ≥0.988); they come from float reduction order / quantized rounding when the attention matrix has fewer masked columns, and never changed a transcript in any tested clip (static DQL does not make it bit-exact either). Failing clips under slicing alone: U24 1008 sliced32 gave 36 tokens/53.5% (vs 23/72.1% full) — still broken; U16 1533/1701/567/1029 unchanged → KV growth is NOT the truncation cause.

Cost (TV 43.37 s, 34 chunks; dynamic DQL unless noted; timing_compare 2-rep means and earlier runs):

| Variant | TV WER/CER % | enc RTF (TV) | chunk ms mean / p50 / p95 | Monsoon6 enc RTF / chunk mean |
|---|---|---|---|---|
| U24 L=32 full cache (old) | 3.66/1.00 | 0.301 (reps 0.2898/0.3117) | 383.6 / 367.6 / 539.0 | 0.211 / 243.3 |
| U24 L=64 slice64 | 3.66/1.00 | 0.226 (reps 0.2276/0.2248) | 288.6 / 286.1 / 330.0 | 0.210 / 241.4 |
| U24 L=128 slice128 | 3.66/1.00 | 0.268 (reps 0.2976/0.2389) | 342.1 / 317.1 / 485.2 | 0.225 / 258.9 |
| TV U24 L=32 full vs sliced32 (diag_rootcause) | 3.66/1.00 | 0.332 → 0.217 | 423.1 → 277.5 (p95 782.2 → 321.2) | — |
| TV U16 L=32 full vs sliced32 | 6.10/1.50 | 0.252 → 0.184 | 321.2 → 234.3 | — |

- Slice W=L cuts TV chunk cost from ~384–423 ms to ~275–290 ms (L32/L64) and ~305–346 ms (L128); long-audio cost is bounded. For U16 (A=16) sliced32 TV enc RTF 0.252→0.184.

### 1.6 H4 — tail/last-chunk mechanics: rejected

- Every failure starts mid-utterance (idx1008 chunk 3–4 of 12; 1533 chunk 1 of 9; 1701 chunk 3–4 of 9; 258 chunk 5 of 13; 1455 chunk 7 of 17), with many chunks remaining.
- Tail zero-lookahead-padding variant (`tail_pad_zeros=True`, last chunk padded to full 40-frame window): U24 idx1008 still 23 tokens / WER 72.1% (unchanged); control idx0 unchanged 18 tokens / 0.0%. Tail handling is not the cause.

### 1.7 Why L=128 (not L=64): new fragility on 60+30 clean idx 258

`L=64` (full or sliced64) fixes idx1008/1533/1701/567/1029 but causes a NEW collapse on 60+30 clean idx 258 (16.04 s, 13 chunks, old L32 was WER 0.0%):

| idx258 config (dynamic) | tokens | WER % | chunk_tokens |
|---|---|---|---|
| L32_full | 98 | 0.00 | [7, 2, 10, 9, 8, 7, 6, 10, 7, 9, 8, 9, 6] |
| L32_s32 | 98 | 0.00 | [7, 2, 10, 9, 8, 7, 6, 10, 7, 9, 8, 9, 6] |
| L64_full | 36 | 65.22 | [7, 2, 10, 9, 8, 0, 0, 0, 0, 0, 0, 0, 0] |
| L64_s64 | 36 | 65.22 | [7, 2, 10, 9, 8, 0, 0, 0, 0, 0, 0, 0, 0] |
| L128_full | 99 | 0.00 | [7, 2, 10, 9, 8, 7, 6, 10, 7, 9, 8, 10, 6] |
| L128_s128 | 99 | 0.00 | [7, 2, 10, 9, 8, 7, 6, 10, 7, 9, 8, 10, 6] |
| L-1_full | 98 | 0.00 | [7, 2, 10, 9, 8, 7, 6, 10, 7, 9, 9, 8, 6] |
| L64_s64_A20 | 59 | 39.13 | [7, 2, 10, 9, 8, 0, 0, 0, 0, 0, 10, 7, 6] |
| L64_s64_A28 | 100 | 0.00 | [7, 3, 10, 9, 8, 7, 7, 9, 7, 9, 8, 10, 6] |
| L64_s64_A32 | 97 | 2.17 | [7, 4, 10, 5, 8, 7, 7, 9, 7, 9, 8, 10, 6] |

L=64 full fails too (so not slicing/DQL-scale); L=128/unlimited pass, as does L=64 with A=28. `L=128`+slice128 also fixes idx1008 and all other known failures; `fixed_eval.json` shows L64+slice64 full-set results for comparison (180 2.55/3.59; 60+30 clean 5.35 due to idx258).

### 1.8 Residual fragility: out-of-set long clip test-clean row 1455 (21.25 s) and blank-loop nature

- In `timing_compare`, U24 L=128 slice128 collapses on test-clean row 1455 (21.25 s, 17 chunks; **not in the 180 or 60+30 subsets**): 39 tokens, WER 63.3%, chunks_tokens [8,3,8,4,7,8,1,0,0,0,0,0,0,0,0,0,0]; L32 full (105 tok, 2.04%) and L64 slice64 (105 tok, 2.04%) pass it; L=256/L=128 full also collapse identically (chunks [8,3,8,4,7,8,1,0,...]) while static DQL does not fix L128 on 1455 (39 tok, 63.3%) but static L64/L32 pass. → collapse is a chaotic sensitivity to legitimate context/L choices, not a unique L=128 bug.
- Fresh predictor-state decode of the tail frames (diag_blankloop): idx1455-L128, idx258-L64, idx1701-U16 → **0 tokens** (encoder-frame region itself decodes as blank even with fresh state = OOD/blank-like features). In contrast idx1008-L32 and U16-1533: fresh-state tail decodes speech and an early blank-run predictor reset (threshold 8 frames = 0.64 s) recovers the full WER 2.3% / 0.0% (1 reset); threshold 16+ is too late and resets can hurt others (idx1029 45.8→70.8%) → predictor reset is not a robust fix; not adopted.
- Robust-probe (`robust_probe.json`): A=28 rescues 1455-L128 (115 tok/14.3%) and 258 (100 tok/0.0%) but re-breaks idx1008 (23 tok/72.1%); A=32 rescues 1455 (108 tok/2.0%) but not tested on all sets; static+A24 passes idx1008/258/1701/567 but U16 A=16 still fails 1701/567/1029. Conclusion: residual long-utterance TDT collapses remain possible (~rare; none on the 180 or 60+30 sets with L128 slice128 A24, but 1 on the extra 21 s clip 1455).

## 2. Fix description (runner-side only; no graph/weight/calibration change)

In `CombinedStreamer.run_lookahead` (temp implementation `stateful_fix/fix_lib.py:run_stream`, `cache_window=128`):
1. Use mask `L=128` for `chunk_full` (keep `A=24` = U24; U16 family requires `A>=20`, A=16 is unreliable).
2. Keep a bounded KV cache of `W = L = 128` frames: after each call, retain only the last `min(past_len + core, W)` frames of `present_key/value` as `past_key/value` (shape `[1,8,128,past_len]`/`[1,8,past_len,128]`).
3. Feed `cache_len = past_len` (number of kept frames) instead of absolute frame count; `attn_mask` is rebuilt with `T_total = past_len + E`; `conv_state`, `sub_start`, core/output slicing and TDT are unchanged.
4. With `cache_window = L` the attended key set is identical to full-cache L (last L cached frames + current E keys) and all relative query–key distances are preserved by the symmetric relative-pos table. Verified: text equal on idx1247/1008/TV, frame maxabs ≤0.04 (dynamic) / 0.057 (static); TV cost bounded (no growth with utterance length).

Note: `U16` as originally defined (A=16) is **not fixed by L/slicing alone**; use A≥20 (e.g., A=20) and L=128 slice128. Static TV-calibrated DQL is optional (see §1.4): it changes TV L128 from 3.66 to 2.44% but Monsoon6 from 6.38 to 7.45%, needs the 223-node static patch + `calib_tv.json`, and still requires A≥20 for U16. Not required for the recommended fix.

## 3. Before/after evaluation

### 3.1 Failing clips recovery

| Clip (test-clean row) | dur s | old U24 (L32) tok / WER % | old U16 (A16) tok / WER % | fixed U24 (L128 slice128 A24) tok / WER % | fixed U20 (L64 slice64 A20) tok / WER % |
|---|---|---|---|---|---|
| idx 1008 | 15.06 | 23 / 72.1% | 69 / 2.3% | **69 / 2.3%** | 69 / 2.3% |
| idx 1533 | 10.25 | 46 / 0.0% | 5 / 91.7% | **46 / 0.0%** | 46 / 0.0% |
| idx 1701 | 10.89 | 58 / 0.0% | 16 / 66.7% | **58 / 0.0%** | 57 / 0.0% |
| idx 567 | 20.00 | 117 / 0.0% | 85 / 33.3% | **117 / 0.0%** | 117 / 0.0% |
| idx 1029 | 10.81 | 64 / 16.7% | 29 / 45.8% | **64 / 16.7%** | 64 / 16.7% |
| idx 258 (new L64 casualty) | 16.04 | — | — | **99 / 0.0%** | — |
| idx 0 (control) | 3.50 | 18 / 0.0% | 18 / 0.0% | **18 / 0.0%** | 18 / 0.0% |

(idx1029 residual 16.7% = same 4-word model error as whole/manual U24 on that clip, full 64-token transcript; idx1008 2.3% = 1 word; all other clips 0.0%.)

### 3.2 Main before/after table

| System | clean WER/CER % | other WER/CER % | TV WER/CER % | Monsoon6 WER/CER % | enc RTF clean/other (or TV) | chunk ms mean / p95 |
|---|---|---|---|---|---|---|
| Libri 180 — U24 old (L32 full, dynamic) | 3.80 / 2.23 | 4.06 / 2.03 | — | — | 0.237 / 0.237 | 279.3 / 444.6 ; 275.1 / 400.1 |
| Libri 180 — U24 L64+slice64 (dynamic; new idx258 failure on 60+30, see below) | 2.55 / 1.05 | 3.59 / 1.76 | — | — | 0.200 / 0.199 | 235.5 / 313.2 ; 231.3 / 313.0 |
| **Libri 180 — U24 FIX (L128+slice128, A24)** | **2.46 / 0.96** | **3.31 / 1.54** | — | — | 0.242 / 0.247 (host contention spikes) | 286.1 / 414.6 ; 287.1 / 419.9 |
| Libri 180 — Sherpa direct baseline (committed) | 2.59 / 0.71 | 3.12 / 1.17 | — | — | 0.117 / 0.121 | — |
| Libri 180 — shipped Frost session wave7 (committed) | 3.28 / 1.78 | 4.73 / 2.41 | — | — | wall 0.507 / 0.497 | — |
| Libri 60+30 — U24 old (L32 full, dynamic) | 2.63 / 1.10 | 2.97 / 0.98 | — | — | 0.220 / 0.215 | 255.8 / 351.7 ; 254.1 / 364.1 |
| Libri 60+30 — U24 L64+slice64 (idx258 regression!) | 5.35 / 3.62 | 3.13 / 1.08 | — | — | 0.201 / 0.203 | 233.4 / 308.3 ; 239.8 / 317.0 |
| **Libri 60+30 — U24 FIX (L128+slice128, A24)** | **2.63 / 1.10** | **3.13 / 1.08** | — | — | 0.302 / 0.241 (contended) | 351.5 / 818.3 ; 284.4 / 409.2 |
| TV — U24 old (L32 full, dynamic; task1) | — | — | 3.66 / 1.00 | — | enc 0.361 (diag runs 0.332–0.361) | 460.0 / 676.3 |
| Monsoon6 — U24 old (L32 full, dynamic; task1) | — | — | — | 6.38 / 2.43 | enc 0.253 | 290.9 / 429.8 |
| TV + Monsoon6 — U24 L64+slice64 | — | — | 3.66 / 1.00 | 6.38 / 2.43 | TV 0.215; Mon 0.199 | TV 274.0/312.1; Mon 228.5/295.1 |
| **TV + Monsoon6 — U24 FIX (L128+slice128, A24)** | — | — | **3.66 / 1.00** | **6.38 / 2.43** | TV 0.271 (timing_compare reps 0.2976/0.2389); Mon 0.297 | TV 345.8/571.6; Mon 342.5/526.4 |
| TV + Monsoon6 — masked R16 ref (committed, not rerun) | — | — | 2.44 / 0.50 | 6.38 / 2.43 | TV dt 0.132 | — |
| TV + Monsoon6 — static TV-DQL + U24 L128 slice128 (optional) | — | — | 2.44 / 0.88 | 7.45 / 3.04 | TV 0.252; Mon 0.238 | TV 321.4/375.3; Mon 273.5/419.7 |

- Libri 180 fixed U24 clean WER 2.46% is now slightly **better** than committed direct baseline 2.59% (CER 0.96 vs 0.71 — number spelling), other 3.31% vs direct 3.12% (+0.19 pp) and much better than shipped session wave7 4.73% (clean 2.46 vs 3.28). Per-clip 180 changes vs old U24: clean idx1008 31→1 edits, 1680 2→1, 2163 6→4, 1470 2→4; other 1200 5→1, 1488 2→0, 1680 2→0; all other clips identical. 60+30: clean WER/CER identical (2.63/1.10), other +1 edit on idx2231 (2.97→3.13% WER, 0.98→1.08 CER); idx258 0.0%.
- TV fixed U24 remains 3.66/1.00% (6 edits vs manual-whole 1.22% / masked R16 2.44%); static TV-DQL+L128 lowers TV to 2.44/0.88% but raises Monsoon6 to 7.45/3.04%.
- U20 fixed (A=20, L64 slice64): failing clips all recovered (table 3.1); TV 3.66/1.00% enc RTF 0.216; Monsoon6 6.38/2.43% enc RTF 0.193; 60+30 clean 4.65/2.80% / other 3.79/1.64% (idx258 partial: 'Who falls upon his knees...' 18 edits, not fixed at A=20 L64); full 180 not run for U20.

## 4. Residual issues & caveats

- **Residual collapse risk remains.** With L128 slice128 A24, zero truncations occurred on Libri 180, Libri 60+30, TV, Monsoon6, and all 5 known failing clips (+ idx258), but out-of-set test-clean row 1455 (21.25 s) still collapses (39 tok, WER 63.3%). L64 slice64 rescues 1455 and 180-set failures but collapses idx258 (60+30 clean 5.35%). Every fixed config tested has at least one long-clip collapse among the ~10 long clips probed; the failure is a chaotic greedy-TDT blank-run response to small streaming-encoder feature deviations (L/A/DQL/slicing each perturb which clip trips). A production hardening would add a collapse detector (e.g., zero-token chunks / blank-duration span while energy/VAD says speech) plus a fallback re-decode with an alternate window/config (or fix the underlying chunk-boundary conv/attention error), not attempted here.
- **U16/A=16 remains broken** on some long clips regardless of L/slicing (and mostly regardless of static DQL): must use A≥20.
- **Static DQL** is neither sufficient nor required: it rescues U24-1008 and U16-1533 and improves static TV L128 to 2.44%, but does not fix U16 1701/567/1029, worsens Monsoon6 to 7.45% (TV-calibrated ranges), and needs the 223-DQL static patch + calib vector (`dql_static/calib_tv.json`, untouched; `combined_lib.build_bytes(static_calib=...)` already supports it in memory).
- **KV slicing numerics:** transcripts identical on every tested clip (idx0/1247/1008/1455/TV/Monsoon), but frames differ by up to 0.04 (dynamic) / 0.057 (static) maxabs (cos ≥0.988) from masked-column count / reduction order / quantized rounding. With L=128 slice128 `T_total` is bounded at 128+40=168 (vs unbounded before), so long-audio cost is bounded; chunk cost is ~10–15% above L=64 slice64 (attention over 168 vs 104 columns).
- **Timings noisy:** host showed contention spikes (occasional 0.6–2.5 s chunks; e.g., 60+30 L128 clean max 2467 ms, 180 clean max 1654 ms). Reported enc RTF/chunk ms should be read as ranges from repeated runs; p50s and the timing_compare 2-rep means are the most stable (TV: old L32 384 ms/0.30 RTF; L64 slice64 289 ms/0.226; L128 slice128 342 ms/0.268 mean, rep1 305 ms/0.239).
- **Not rerun / committed refs:** direct 180, session wave7, masked R16 are quoted from committed results; no repo edits; `calib_tv.json` untouched; no `.onnx` written to disk; lock released.

## 5. Artifacts (temp dir `stateful_fix/`)

- Scripts: `fix_lib.py` (KV-slice/tail runner), `diag_rootcause.py`, `diag_context.py`, `diag_258.py`, `eval_static_h1.py`, `static_fix_check.py`, `robust_probe.py`, `diag_blankloop.py`, `eval_fixed.py`, `eval_fixed2.py`, `timing_compare.py`, `make_report_fix.py`.
- JSONs: `diag_rootcause.json`, `diag_context.json`, `diag_258.json`, `h1_static.json`, `static_fix.json`, `robust_probe.json`, `diag_blankloop.json`, `fixed_eval.json` (L64+slice64), `fixed_eval_l128.json` (L128+slice128), `timing_compare.json`, `summary.json`.
- Logs: matching `*.log` files.
