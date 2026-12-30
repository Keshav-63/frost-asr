# Paced wall-clock token latency — U24 vs U24H14 (MEASURED)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

`experiments/paced_token_latency.py` at rate=1.0 (absolute monotonic real-time feed, 100 ms quanta),
22 utterances (12 canaries + 10 Libri90), 1,187 token events per config, heavy lock held.
Results: `results/paced_token_latency_u24.json`, `results/paced_token_latency_u24h14.json`.

| Metric | U24 | U24H14 | Δ (H14 − U24) |
|---|---|---|---|
| **TTFT p50** | 3.391 s | **2.703 s** | **−0.688 s (−20.3%)** |
| TTFT p95 | 3.620 s | 2.870 s | −0.750 s |
| token lag p50 | 2.585 s | 2.496 s | −0.089 s |
| token lag p95 | 3.284 s | 3.278 s | ~same |
| inter-chunk gap p50 | 1.266 s | 1.281 s | ~same (1.28 s cadence) |
| EOS finalize p50 | 0.360 s | 0.328 s | −0.032 s |
| compute RTF | 0.1763 | **0.1589** | **−9.9%** |
| chunk ms mean | 200.4 | 180.3 | −10.0% |

## Plain-English reading

- **First words:** U24 3.39 s → H14 **2.70 s** after you start speaking (chunk-0 is 32 frames = 2.56 s
  of audio + ~0.15 s compute). H14 is both faster to first token *and* more accurate on Libri90.
- **Steady state:** about **2.5 s behind your speech in both configs** (median token lag), with words
  arriving in bursts every ~1.28 s. H14 does **not** change the steady-state commit geometry, so it
  does not solve live-caption latency.
- **Throughput:** both sustain real time comfortably (5.7–6.3× faster than audio, no falling behind).
- Sub-second final-quality captioning remains unachieved; a mutable preview (MT-KV/lookahead) is the
  only path to ~1 s visible text and it carries the accuracy/flicker costs measured in Exp 1A/1B.
