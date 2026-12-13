# Phase 1 — Falsification results (measured 2026-12-13, VM keshav-dev-vm)

Question: can frozen, globally-contextual encoders be streamed by caching
state and selectively repairing history? All numbers below are
**MEASURED-LOCAL** (this repo, VM, 1 thread) unless marked otherwise.
Pre-registered kill criteria (README): dense change >80% of old frames beyond
ε=1% rel-L2 at deep layers after a 320 ms append; stale-cache rel-WER
degradation >50%; >40% repair needed for +10% rel-WER; offline RTF ≥1;
normalisation substitution alone busting WER.

## 1. IndicConformer Hindi (sherpa int8 export, sha256 in artifacts/model_inventory.json)

Black-box arms, MUCS bench first-20 sorted (118 s, single talker — small-n
smoke-class evidence, not a benchmark claim), `frost.wer` normaliser:

| Arm | WER | CER | RTF (1 thread) |
|---|---|---|---|
| offline (whole utterance) | 0.4944 | 0.4826 | 0.0929 |
| naive independent 2 s chunks | 0.8427 | 0.6968 | 0.0912 |
| naive independent 4 s chunks | 0.6255 | 0.5872 | 0.0906 |
| sliding 6 s window / 2 s step, agreement-commit | 0.5506 | 0.5274 | 0.1630 |
| sliding 10 s / 2 s | 0.4944 (= offline) | 0.4826 | 0.0931 — degenerate: all clips ≤10 s |

Peak RSS ≤392 MB. Interpretation:

- **Offline RTF ≥1 criterion: does NOT fire.** The int8 export runs at
  RTF 0.09 on 1 physical core — compute headroom exists; caching is not
  needed to reach real-time offline, streaming is about *latency structure*,
  not raw speed. (RUNBOOK's 0.23 route RTF included repeated partial decodes.)
- **Context sensitivity is severe:** naive chunking collapses (+35 pts WER at
  2 s, +13 pts at 4 s). Any frozen streaming scheme must supply context the
  naive path lacks — this is the burden reflow must carry.
- Sliding-window buys back most of the loss (+5.6 pts / +11% relative vs
  offline) at 1.75× compute and ≥2 s algorithmic step latency — far from a
  640 ms tier. It is the baseline to beat, not a solution.
- MUCS-hi WER ≈49% offline is *not* comparable to the FLEURS-hi ~6.5%
  figure (read speech, different normaliser/split — see historical CSV).

## 2. Repair-density probe — Whisper encoder (global-context test case)

`experiments/probe_density_whisper.py`: encoder-only load (transformers
5.27, `use_kernels=False`), both inputs padded to Whisper's fixed 3000-frame
mel (zero-pad training semantics), append 320 ms, compare pre-cut encoder
positions per layer. Monsoon bench audio, 1 thread.

Whisper-base, 7 utterances (`results/probe_base8.json`, peak RSS 456 MB),
deepest layer (6) by distance-from-cut bucket (encoder frames, 20 ms each):

| Bucket | mean rel-L2 | frac >1% | frac >5% | frac cos<0.99 |
|---|---|---|---|---|
| 0–5 (≤100 ms) | 0.520 | 1.000 | 1.000 | 1.000 |
| 5–15 | 0.267 | 1.000 | 1.000 | 0.800 |
| 15–40 | 0.121 | 1.000 | 0.800 | 0.291 |
| 40–100 | 0.078 | 0.972 | 0.626 | 0.103 |
| 100+ (>2 s) | 0.042 | 0.956 | 0.184 | 0.029 |
| **all history** | — | **0.968** | **0.423** | **0.135** |

Whisper-tiny (1 valid utterance, smoke): deepest all-history frac>1% = 0.997.

Findings:

- **Density criterion fires at ε=1%** (96.8% > 80% threshold) for Whisper-base.
  Strict-ε sparse repair is dead for this model class: *every* block touches
  essentially every historical position at deep layers.
- Change is nevertheless **distance-decaying and depth-amplified**
  (layer-1 far-field mean rel 0.8% → layer-6 far-field 4.2%; layer-0 ≈ 0
  beyond ±5 frames, validating the harness). At ε=5%, 82% of far-field
  (>2 s) positions are below threshold — a bounded repair horizon (~last
  2 s carries all large changes) is *plausible*, but whether the residual
  ~4% far-field drift is WER-harmless is **unproven** and compounds across
  successive appends. That is a Phase-3 WER-level question, not settled here.
- Caveat: 30 s-pad semantics inflate global coupling (appended audio steals
  softmax mass from pad-sink frames). A variable-length encoder
  (IndicConformer) may couple less — or more (17 layers vs 6) — only the
blocked Kaggle probe can measure it.

## 3. Control-arch attempt (Candidate A Zipformer2) — FAILED instantiation

`results/probe_zipformer_evalmode_NOTCAUSAL.json`: adapting the prior
session's torch path yielded far-bucket mean rel-L2 **0.32**, 80%
cosine-broken — proof that this eval path runs **full-context (non-causal)**
attention, despite `causal=True` config. This says nothing about the model's
true streaming mode (already evidenced by REPORT_V18's sherpa
OnlineRecognizer feed: genuine token events, RTF 0.058). A valid causal
control needs the streaming/chunked encoder API, deferred.

## 4. Blocked arms (not faked)

- **IndicConformer per-layer density + `per_feature` normalisation ablation:**
  BLOCKED — gated `.nemo` absent from VM, NeMo not installed (disk 4.7 GB free).
  Requires Kaggle (HF token in Secrets only) — see `docs/ENVIRONMENT_AUDIT.md`.
- **True stale-cache WER arm:** needs internal encoder state (torch Indic or
  Whisper decoder-level freeze test); black-box naive/sliding are the current
  proxies. This is the decisive Phase-3 experiment.

## 5. Verdict vs kill criteria

| Criterion | IndicConformer | Whisper-base (proxy) |
|---|---|---|
| Dense change >80% @ε=1% | UNKNOWN (blocked) | **FIRES (96.8%)** |
| Stale-cache WER collapse | naive proxy collapses (+71% rel @2 s) | **H=0 collapses (75% WER); H=100 (2 s) within +3% rel — see §6** |
| Offline RTF ≥1 | does not fire (0.09) | encoder-only probe 2.4 s/utt fwd — not a system RTF |
| Normalisation substitution | UNKNOWN (blocked, `per_feature`) | n/a (fixed mel) |

**Conclusion:** `frozen_reflow` as *sparse* repair is falsified for
Whisper-class fixed-window encoders at strict tolerance; horizon-limited
repair remains an open Phase-3 hypothesis. For IndicConformer the premise is
**unproven and currently not credible** (extreme context sensitivity +
unresolved utterance normalisation), pending the Kaggle torch probe.
The gated adaptation track (cache-aware fine-tune per
`RESEARCH_NEMO_INDIC_STREAMING.md`) is now the leading path to usable Hindi
streaming; frozen work continues only behind the Phase-3 WER-level gate.

## 6. Stale-horizon WER test — Whisper-tiny (added after first verdict)

`experiments/stale_horizon_whisper.py` (Monsoon, 10 valid utts, greedy decode,
1 thread, peak RSS 561 MB). Encoder outputs from growing prefixes are
assembled with positions older than horizon H frozen; the decoder then
generates from the assembled output. (Assembly bug found+fixed during smoke:
initial version silently unfroze the prefix — `scripts/debug_stale.py`
records the before/after; results above are from the fixed assembly.)

| H (enc frames / seconds) | WER | vs offline |
|---|---|---|
| 0 (freeze at first touch) | 0.7542 | collapse (early-EOS truncations) |
| 25 (0.5 s) | 0.2288 | +74% rel |
| 50 (1 s) | 0.1653 | +26% rel |
| **100 (2 s)** | **0.1356** | **+3% rel — inside gate** |
| 250 (5 s) | 0.1695 | non-monotonic small-n flips |
| None (offline) | 0.1314 | reference |

Interpretation: horizon-limited repair **survives at WER level** for
Whisper-tiny at H≈2 s — the decoder tolerates far-field stale drift, and
per-utterance encoder drift decreases monotonically with H (e.g. utt1
mean-rel 0.205 → 0.029 → 0). Caveats: tiny (4 layers) not base (6) or Indic
(17); greedy not beam; n=10; assembled states mix final-layer outputs from
different prefix runs (a real engine must recompute the tail per-layer —
Phase 3 build, cost unmeasured). H=250 non-monotonicity is small-n token
flips, not a trend.

Updated verdict: strict sparse repair dead; **bounded-horizon (≥2 s) tail
repair is the surviving frozen hypothesis** and the Phase-3 engine design.

## Next experiments (priority order)

1. Whisper-base stale-horizon (limit 5, RSS-risk) or tiny×20 to firm up H curve.
2. Kaggle: Indic `.nemo` → per-layer density + normalisation ablation (val split).
3. Phase-3 engine: per-layer tail recompute (last 2 s) with frozen prefix
   states; measure true compute saving vs prefix-redecode assembly simulation.
4. Long-form sliding cost on `long10_hi.wav`: where windowed baselines break.
5. True causal-mode density control via streaming encoder API (Candidate A).
