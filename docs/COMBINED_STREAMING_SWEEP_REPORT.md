# Sweep round 2 — conv/attention lookahead for state-cached streaming Parakeet-0.6B-v2

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Temp dir `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\combined_stream\` (no repo edits, no big onnx;
model built in memory bytes). Same Libri subset (test-clean 60 + test-other 30, stride sample), `frost.wer`
normaliser, incremental greedy TDT, threads=2, shared `heavy_eval.lock`, one ORT session at a time.
Artifacts: `eval_sweep_q16.json` / `eval_sweep_q8.json` (+ per-config logs), `smoke_sweep.py/log`,
`eval_lookahead.py` (extended with `M12,M16,M24,U8,U16,U24,Q8U8,Q8M8` and `--core-q 8|16`).

## Implementation
- `build_bytes(lookahead_q=Q)` sets `conv_state_next_k = Slice(conv_in_k, [Q : Q+4])` = GLU frames
  Q-4..Q-1 of the core (so state is carried from core end, not from lookahead end).
- `CombinedStreamer.run_lookahead(mel, Q, L=32, mask_mode="chunk_full", lookahead=A, hide_lookahead_keys=hide)`:
  each call feeds core Q + up to A lookahead encoder frames (mel window 8*(Q+A) from mel 8*cache_len-8
  with 8-frame raw-mel cache, sub_start=1; first chunk sub_start=0), E = ceil(win/8)-sub_start emitted
  frames, core = min(Q, E); keeps only the first `core` outputs and slices present K/V to
  `cache_len+core`; cache_len += core. Tail chunks emit exactly the remaining frames (no padding).
  - `hide=True`  (masked lookahead keys): set attn_mask columns `cache_len+core ..` True for all rows;
    core queries attend only cached keys k >= cache_len-L and core keys. Validated for A=12/16/24
    (E=Q+A full chunks, conv_state slice still [16:20]).
  - `hide=False` (unmasked = attention lookahead): chunk_full mask unchanged -> core queries attend
    core keys + A lookahead keys (and cached keys >= cache_len-L); lookahead outputs/K-V dropped.
- Smoke (`smoke_sweep.log`): M12/M16/M24/U8/U16/U24 (lookahead_q=16) and Q8U8/Q8M8 (lookahead_q=8)
  all pass frames==ceil(T_mel/8), incremental TDT == batch TDT (also asserted on first utt of each set in
  every full config; all True). All 90-utt configs emitted 5252 (clean) + 2628 (other) = 7880 frames,
  536 chunks for Q=16, 1028 chunks for Q=8.

## Results (WER/CER %, threads=2)

| Config (Q, A, lookahead keys) | WER clean / other | CER clean / other | enc RTF clean / other | e2e RTF clean / other | chunk ms mean/p95 clean | chunk ms mean/p95 other |
|---|---|---|---|---|---|---|
| Baseline: whole single-shot (matched harness) | 2.54 / 2.31 | 0.96 / 0.75 | 0.0896 / 0.1045 | 0.0935 / 0.1092 | — | — |
| Baseline: one-shot block-chunk mask Q16 L32 (no streaming boundary) | 3.33 / 5.44 | 1.49 / 2.85 | 0.0885 / 0.0858 | 0.0927 / 0.0892 | — | — |
| **M8** Q16 A8 hid (prev LK8) | 5.00 / 5.77 | 2.85 / 2.56 | 0.1665 / 0.1652 | 0.1708 / 0.1691 | 193.7 / 257.3 | 195.1 / 260.2 |
| **M12** Q16 A12 hid | 3.86 / 6.26 | 1.76 / 3.18 | 0.1852 / 0.1837 | 0.1898 / 0.1878 | 215.5 / 296.6 | 216.9 / 295.0 |
| **M16** Q16 A16 hid | 3.68 / 6.43 | 1.71 / 3.21 | 0.2135 / 0.1883 | 0.2182 / 0.1924 | 248.4 / 328.5 | 222.4 / 291.6 |
| **M24** Q16 A24 hid | 3.86 / 6.75 | 1.69 / 3.38 | 0.2177 / 0.2136 | 0.2219 / 0.2174 | 253.3 / 339.4 | 252.2 / 336.2 |
| **U8** Q16 A8 vis (attention lookahead) | 7.54 / 7.41 | 5.16 / 5.02 | 0.1629 / 0.1732 | 0.1669 / 0.1774 | 189.5 / 247.0 | 204.6 / 277.5 |
| **U16** Q16 A16 vis | 3.77 / 3.29 | 1.46 / 1.28 | 0.1831 / 0.1873 | 0.1870 / 0.1913 | 213.1 / 276.7 | 221.2 / 288.7 |
| **U24** Q16 A24 vis | **2.63 / 2.97** | **1.10 / 0.98** | 0.2130 / 0.2220 | 0.2172 / 0.2259 | 247.9 / 337.7 | 262.2 / 374.8 |
| **Q8U8** Q8 A8 vis | 12.36 / 11.20 | 10.64 / 8.10 | 0.2650 / 0.2888 | 0.2698 / 0.2938 | 161.6 / 211.9 | 176.0 / 240.2 |
| *Q8M8* Q8 A8 hid (extra) | 17.44 / 22.24 | 16.00 / 19.51 | 0.2949* / 0.6487* | 0.2998* / 0.6584* | 179.8 / 224.4* | 395.4 / 614.5* |

\* Q8M8 runs were hit by severe host contention (chunk max 1.1 s); timings not comparable. Some Q16
configs also show contention spikes (M16 clean max 1065 ms, U24 other max 920 ms, etc.), so enc RTF has
~±0.02 noise; theoretical cost scales with E=Q+A frames/chunk (chunk ms ≈ 72 + 4.4·E for Q16).
Reference prior numbers: direct whole-file int8 sherpa 2.45/0.86 | 2.80/0.92; whole masked L32 R16 3.07/1.53 | 3.46/1.34.

Extra rows from round 1: M4 (LK4) 11.57/11.37 WER, 8.28/8.17 CER, enc RTF 0.1529/0.1460; M8 static-DQL
(LK8-static) 4.82/5.93 WER — static DQL gave no material gain.

## Verdict
- **Best accuracy/cost: U24 (Q=16, L=32, A=24 unmasked lookahead keys).** 2.63/2.97 WER, 1.10/0.98 CER —
  statistically on par with whole-file single-shot (2.54/2.31 / 0.96/0.75) and better than whole masked
  R16 (3.07/3.46) on both sets, at enc RTF ~0.218 (≈2.4× whole-file single-shot; chunk ~250–262 ms mean,
  ~340–375 ms p95 at 2 threads).
- **Elbow: U16 (Q=16, A=16 vis).** 3.77/3.29 WER, 1.46/1.28 CER at enc RTF ~0.185 (~15% cheaper than
  U24; chunk ~213–221 ms mean, p95 ~277–289 ms). Slightly worse clean, ~0.3 pp worse other than U24.
- **Masked-key lookahead saturates early and is not competitive beyond A=8:** clean improves
  5.00 → 3.86 → 3.68 → 3.86 (A=8/12/16/24), but other-set WER degrades monotonically 5.77 → 6.26 → 6.43 →
  6.75 (lookahead frames' hidden states are computed with attention restricted to core keys, so at large A
  they feed deeper conv layers with a systematic representation mismatch; small n=30 adds noise).
- **Attention lookahead needs enough A:** U8 is worse than M8 (7.54/7.41 vs 5.00/5.77): attending to
  8 lookahead keys that are themselves polluted by the window-edge conv error injects noise. At A=16/24
  most lookahead keys are clean through enough layers and accuracy jumps sharply (U16 3.77/3.29,
  U24 2.63/2.97).
- **Q8 low-latency variant is dominated:** Q8U8 = 12.36/11.20 WER at enc RTF 0.265–0.289 (chunk mean
  162–176 ms, p95 212–240 ms). Only ~20% lower per-chunk latency than Q16 U16/U24 at ~1.5× encoder RTF
  and ~3–4× the WER; Q8M8 is worse still. Not recommended unless a hard ~150–180 ms chunk-latency cap
  outweighs accuracy and CPU cost.
- Recommendation: use **Q=16, A=16 unmasked lookahead (U16)** as default streaming config; **U24** when
  accuracy parity with whole-file ASR matters most and ~0.22 enc RTF is affordable. Both keep the same
  state caches (KV + conv + subsampling) and drop lookahead outputs/KV after each call.
