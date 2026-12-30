# Exp 1.1 (M2-S1) — zero-pad-free sliding-prefix + LA-2 (MEASURED, 1416 rows)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Run: `experiments/exp11_sliding_prefix_la.py --datasets libri90,long27,tv --w-caps 3.2,4.8 --hops 0.48
--la-k 2 --holdbacks 0 --no-paced` (12 configs × 118 utterances; `results/wave16_exp11_sliding_prefix.json`).

## WER(h_right) — interim transcript quality (Whisper proxy, %)

| W_cap | h=0 | h=2 | h=4 | h=6 | h=8 | h=12 |
|---|---|---|---|---|---|---|
| 3.2 s | 5.432 | 4.876 | **5.628** | 5.137 | **4.876** | 5.334 |
| 4.8 s | **3.338** | 3.730 | **4.254** | **3.272** | 3.730 | 3.305 |

- **The zero-pad-free mechanism works at the interim level**: h=4 (320 ms) WER is 4.25–5.63% vs
  Exp 1A's 18.17% for the same horizon on chunked U24, and W4.8 h=6 is **3.27%** — close to U24's
  committed 2.53% on Libri90. No zero-padded keys, no DQL chunk drift, no collapse states.
- Best accuracy comes with the larger 4.8 s buffer; smaller 3.2 s buffer costs ~1–2 pp.

## Why it is NOT a ship candidate (three hard failures)

1. **Committed-text WER is 40.4–53.9%** (`commit_wer_percent` across all 12 configs): the LA-2
   LocalAgreement commit path mangles the output (`eos_conflict_count=828`). The interim transcripts
   are good, so this is an integration/commit-policy failure, not an encoder failure — but until the
   commit policy is fixed, end-users cannot get final text this way.
2. **RTF 0.548–0.668 mean** (per-config), with many long-clip rows at 0.75–1.06: above the plan's
   ≤0.55 PASS band and brushing the 0.75 KILL line. Whole-prefix re-encode at hop 0.48 s is too
   expensive even at W_cap 3.2 s (matches the Phase 0 derived analysis).
3. **Paced latency is unmeasured** (`--no-paced` was used for the WER(h) grid; interim/commit lag and
   TTFT are null). Retraction rate is high (111–155 per 1000 words), so flicker would be visible.

## Verdict
DIAGNOSTIC / not promoted. Valuable positive evidence: **zero-pad-free sliding-prefix interim text at
320–480 ms horizon is accurate enough to use as a mutable preview** (3.3–5.6% WER). What blocks
production: commit policy correctness (LA-2 conflict handling) and per-hop re-encode cost. Next
levers: (a) fix/replace the LA commit policy for this transcript stream (the Exp 1.3 sweep already
showed strict LA causes spine conflicts), (b) reduce re-encode via incremental/spine-KV reuse
(Exp 1.3) or larger hop with adaptive guard, (c) then run the paced latency gate.
