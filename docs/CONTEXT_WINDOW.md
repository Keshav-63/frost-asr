# Context-Window Commit Engine (no-training path that works)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

## Method

Buffered overlap-and-commit over the **unchanged** sherpa IndicConformer graph
(`frost/context_engine.py`, engine route `ctxwin`):

- Slide a `W`-second mel window every `S` seconds; run the offline graph per window.
- Commit encoder frame g only when the current window gives it ≥`L` left and
  ≥`R` right context (waived at stream start/end; commits only from full windows).
- Provisional text from the latest window; committed text is append-only.
- Compute ≈ offline × (W/S); commit latency ≈ R + S + one window decode.

This is the Stateful-Conformer "buffered streaming" / Mas-Molla emission-policy
family — the only no-training family with published near-offline accuracy
(LA-2: Parakeet within +2–7% rel of offline at Lmax=20 s/Lc=2 s). Three parallel
research agents converged on exactly this ordering; stale-state repair and
zero-shot cache-export are falsified/dead ends (see PHASE1/PHASE3 docs).

## Measured frontier (VM 1-core, sherpa int8 graph, `experiments/indic_context_commit.py`)

MUCS×20 short clips (≤10 s; single window ⇒ ≈offline by construction):
W12/S2/L2/R2 window-norm: **WER 46.4%** (offline-class; cf. sherpa offline
49.4% with corrected normaliser — frontend differences), RTF 0.09, lat p50 3.0 s.
Naive chunks measured earlier: 84.3%. Sliding-6s agreement: 55.1%.

Long-form `long10_hi.wav` (121.7 s read speech; offline ref engine_v31 WER 9.98%):

| Config | WER | CER | RTF | lat p50 | lat p95 |
|---|---|---|---|---|---|
| W20 S2 L2 R4 window | 23.97% | 14.6% | 0.92 | 5.1 s | 13.9 s |
| W20 S4 L2 R4 window | **19.1%** | 12.2% | **0.52** | 6.2 s | 13.9 s |
| W12 S2 L2 R2 window | 35.6% | 26.0% | 0.53 | 3.1 s | 5.9 s |
| W30 S5 L3 R6 window | 21.7% | 15.4% | 0.74 | 8.8 s | 23.9 s |
| W20 S2 global-norm (oracle) | 35.6% | 26.7% | 0.94 | 5.1 s | 13.9 s |

(n=1 file for long-form — indicative, not a benchmark claim. Latency p95 is
inflated by frames committed in late windows plus EOF waiver timing.)

Why long-form still loses ~2× vs offline: a 17-layer conformer with kernel-31
convs has an effective receptive field spanning the whole utterance; truncating
context at window edges perturbs every layer (measured density) and per-window
normalization shifts inputs. Bigger windows/steps trade RTF and latency for WER
along the frontier above; there is no free parameter left within no-training.

## VAD-segment hybrid (better long-form path, measured)

Segment the stream at silence boundaries (Silero VAD), decode each segment
whole with the unchanged offline graph (per-segment utterance stats +
bidirectional context inside the segment; trailing silence is free right
context), commit at segment end (`frost/vad_engine.py`, route `vad`).
Long-form `long10_hi` (121.7 s; offline ref 9.98%):

| Method | WER | RTF (compute) | Notes |
|---|---|---|---|
| ctxwin W20/S4/L2/R4 | 19.1% | 0.52 | best static-window config |
| VAD pad 0.15 | 14.61% | 0.087 | 13 segments, median 6.9 s |
| **VAD pad 0.4** | **12.36%** | **0.092** | best grid point |
| VAD pad 0.7 / ms0.8+pad0.4 | 13.11% | 0.09–0.099 | no further gain |
| VAD min-silence 0.3 | 21.72% | 0.085 | shorter segments hurt |
| **Session (streaming pushes, pad 0.4)** | **13.86%** | 0.17 wall | `results/engine_vad_long10_pad04.json`; 12 commits, first at 9.3 s fed, RSS 550 MB |

Remaining gap to offline (12.4 vs 10.0): boundary splits (a word cut across
segments) and short-segment stats noise. Commit latency ≈ segment length
(1–16 s here) — worse than ctxwin's ~2–6 s for short segments, far better
accuracy/compute. Force-cut at 20 s bounds pause-free speech.

## Engine integration

```python
engine = FrostASR.from_indic_context_window(
    onnx_path, nemo_path, tokens_path,
    window_s=20.0, step_s=4.0, left_s=2.0, right_s=4.0, norm_mode="window")
session = engine.create_session()   # push_audio / finalize / certificate
```

Demo: `scripts/run_demo.py --route ctxwin ...` prints provisional/commit events
with the immutability invariant asserted by the gate tests (25/25 unit tests).

## Candidate sweep (HF hunt, measured on this VM where noted)

| Candidate | Type | MUCS×20 / bench | RTF 1-core | Verdict |
|---|---|---|---|---|
| Salesken FastConformer streaming (betterflow sherpa int8 166 MB) | true online NeMo-CTC | WER 56.6% (first token 1.3 s fed) | 0.055 | Works unpatched on sherpa 2.0.4, but Hindi-only vocab (4 Latin tokens) — poor Hinglish. Not better than Candidate A. |
| Yassharth indicconformer-hi-ctc-edge (int8 177 MB) | offline sherpa CTC | WER 49.1% | 0.083 | ≈ parismita export (49.4%); smaller Hindi-sliced vocab. Drop-in offline replacement, no streaming gain. |
| SraVaani sherpa online (628 MB) | true online NeMo-CTC | vaani-hi 29.6% (card) | peak RSS ~1.5 GB claimed | **Does not fit 842 MiB VM** — not tested here. Best online Hindi WER found; revisit only on bigger hardware. |
| Nemotron-3.5 sherpa int8 160 ms (already on VM) | true streaming RNNT | prior-session measure | RTF 26–32 on this VM | Infeasible here despite external laptop reports (~0.14). |
| Candidate A Zipformer2-CTC P3 (betterflow-hindi-streaming-ctc = same weights) | true online sherpa | MUCS 46.4% (prior) | 0.058 | Best true-streaming Hinglish option on this hardware today. |
| Henil1/indic-lekhan 640ms int8 (28 MB) | true online sherpa transducer | smoke-hi×20 **20.3%** (stripped `hi>`), MUCS×20 53.2% | 0.033, RSS 131 MB, first token 0.8 s fed | **Best true-streaming pure-Hindi** measured; Indic-only BPE (no Latin) loses on Hinglish. Published IndicVoices-valid 15.4% (checkpoint-selected dev). |

### With-Frost vs direct-sherpa (same clips, 1 thread, `experiments/engine_bench.py`)

| Route | Direct sherpa WER/RTF | Frost session WER(committed)/RTF | First-commit (fed audio) |
|---|---|---|---|
| Henil MUCS×20 | 53.2%* / 0.032 | 53.2% / 0.032 | 2.24 s (gate holdback vs 0.8 s first token direct) |
| Henil smoke-hi×20 | 20.3%* / 0.033 | 20.3% / 0.032 | 3.52 s |
| CandA MUCS×20 | 46.4%† / 0.058 | **56.6%** / 0.060 | 2.08 s |
| CandB Monsoon×20 | 22.5%† (×100) / 0.034 | 23.5% / 0.034 | 3.52 s |

\* lang-token stripped. † prior-session normaliser (matra-stripping) — not directly comparable.

Finding (corrected): Frost gate is WER-neutral on Henil/CandB. The CandA
56.6% vs prior-session 46.4% gap was **not** a gate stall: the alignment-
tolerant gate fix (commit tail words via sequence alignment after a spelling
flip, committed prefix still immutable) was deployed and re-benched — final
committed text byte-identical, WER 56.55% both before and after
(`results/engine_candA_mucs20{,_gatefix}.json`). The 46.4% figure came from
the prior session's matra-stripping normaliser (`frost/wer.py` docstring),
which is not comparable. A no-gate direct-sherpa isolation bench
(`experiments/direct_native.py`, same clips + this repo's normaliser) closed
the question: **direct CandA 56.55% = through-Frost 56.55%; direct Henil MUCS
53.18% = through-Frost 53.18% — gate cost on final text is exactly 0.00 pts**
(`results/direct_{candA,henil}_mucs20.json`). Session-level ctxwin bench bug
**fixed**: the session decoded growing-prefix windows every step plus
re-extracted the 523 MB frontend per session (RTF 1.37, died clip 15/20).
Rewritten to evaluator-style fixed grid windows + process-shared resources:
**session MUCS×20 WER 0.4644 (identical), RTF 0.135** — real-time capable.
Note: clips shorter than the window commit only at finalize (honest grid
semantics), so first-commit latency shows None on MUCS. Long-file session
check (demo, W20/S4/L2/R4 on long10_hi): completes cleanly, wall RTF 0.56,
committed WER **17.60%** (evaluator path 19.1% — per-window mel slicing
differs slightly), replay 4.4x.
Gate holdback still delays first commit ~1.5–2.7 s beyond sherpa's first
token — tune `hold_words` per route (transducer: 1; CTC: 2).

## Route selection (measured complementarity)

Second long file `long_hi3` (36.8 s) flips the ranking: ctxwin W20/S4 gets
**6.33%** (window covers most of the file) vs VAD-segment 18.99% (pad 0.4;
a 1.76 s fragment segment injects junk words; segment merging does not fix
it — 18.99% at min-seg 4/7). Frame-level segment-context commit
(`experiments/vad_frame_hybrid.py`, decode ±4 s context, commit core frames)
lands between (hi3 11.4%) but loses on long10 (19.5% vs plain VAD 12.36%;
segment-norm variant collapses to 36.7%) — boundary frame-slicing cuts
tokens mid-piece. **Dominated on both files; not adopted.**

Guidance: utterances ≲40 s or pause-free dense speech → ctxwin; long-form
with natural pauses → VAD-segment. Both routes are built (`ctxwin`, `vad`).

## Honest positioning

- Short-utterance dictation (≤12 s): ≈offline quality, RTF ~0.1, first commit
  after first full window. **Best no-training accuracy/compute point found.**
- Long-form continuous: VAD route 12.4–13.9% (offline 10.0%) at RTF ~0.09–0.17
  with segment-length commit latency — captioning/dictation usable.
- Sub-second true streaming still requires a streaming-native model
  (Zipformer routes in engine v1: RTF 0.03–0.06, WER 22–46% measured) or training.
