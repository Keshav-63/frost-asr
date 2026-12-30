# Phase 4 Report — Model bench (Tier S)

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Gate H4 verdict: PASS on RTF (≤0.5), FAIL on strict RSS ≤450 MB for the session
config (496 MB measured; offline decode 343 MB passes). Fits the 842 MiB VM.**

## Candidates benched (dev = Monsoon×20 + jargon clip1; solo, load logged)
| Model | Mode | Monsoon×20 WER | RTF | RSS | Clip1 entities |
|---|---|---|---|---|---|
| parismita-en (control, offline) | offline sherpa | 10.48% | 0.035 | 383 MB | LED/UIs/50/MediaTek/Loomio wrong |
| **Parakeet TDT-CTC 110M int8** | offline sherpa | **8.50%** | 0.038 | 343 MB | **LED ✓ UIs ✓ DDR ✓ Pentonic ✓** (MediaTek/Loomio/50-watt still wrong) |
| Frost EN VAD + parismita-en | session | 12.18% | 0.159 wall | 527 MB | (v1 live garbage was mic acoustics, see P0) |
| **Frost EN VAD + Parakeet-110M** | session | **7.93%** | 0.163 wall | 496 MB | segment decodes = offline quality |
| NeMo transducer-480 (native baseline) | native streaming | 17.85% | 0.154 | 278 MB | — |
| Zipformer-EN69 / Zipformer-small CTC (native) | native streaming | 34.56% / 35.69% | 0.081 / 0.052 | 166 / 137 MB | — |

Scripts: `experiments/bench_offline_nemoctc.py` (offline rows),
`experiments/engine_envad_bench.py --model/--tokens` (session rows).
Results: `results/parakeet110_monsoon20.json`, `results/parakeet110_clip1.json`,
`results/engine_envad_parakeet_monsoon20.json`, Phase-0 parismita-en rows in
`docs/PHASE_0_REPORT.md` lineage (results/en_frontend_wer.json sherpa column).

## Heads check (spec §6)
Parakeet ONNX (`experiments/inspect_onnx.py`): single output `logprobs [T,1025]`,
CTC branch only, `subsampling_factor=8`, `normalize_type=per_feature`, vocab 1025
(blank last). Logit-path compatible with the P1 adapter unchanged.

## Decision
- **Tier-S EN acoustic model switches to Parakeet TDT-CTC 110M int8.**
  Live envad server defaults to it (`FROST_EN_MODEL`/`FROST_EN_TOKENS` revert to
  parismita-en). Session WER 7.93% beats offline whole-file 8.50% (segment norm
  on conversational clips; within noise, n=20).
- Moonshine tiny/base: **not benched** — window-level only (no CTC logits, no
  hotword path per spec §6); deferred behind Parakeet, stated plainly.
- fp32-vs-int8 jargon delta + Tier-M (PC) models: not run this phase (PC has no
  sherpa/torch installed locally; VM Tier-S is the production target).
- RSS: session 496 MB > 450 MB gate. Contributors: sherpa recognizer + VAD +
  Python/numpy + provisional segment copies. Offline decode alone is 343 MB.
  Mitigation queued: vad_buffer_s 600→120, provisional span cap already 6 s in
  v2 (VAD session provisionals decode segment-local ≤15 s). Re-measure after trim.

## Next step
P5 Hindi/Hinglish port (same shell, Hindi manifest; ctxwin re-run under new
commit policy + §5.7 ablations), then P6 live UX + P7 decision. P8 gated on P3/P4.
