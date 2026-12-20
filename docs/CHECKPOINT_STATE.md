# Frost-ASR Checkpoint — 2026-12-19 baseline + 2026-12-20 `final_pass="smart"` full run

## 2026-12-20 update — full LibriSpeech with `final_pass="smart"` (head `9df71e8` + harness hardening)

- Same `U24` streaming engine (rel-pos trim, running block-causal normalizer), plus stop-time
  whole-file refinement when streaming text has a digit **or** utterance ≥ 6.0 s; collapse fallback
  unchanged. Pure 1-pass `stream_text` is identical to the baseline on all 5,559 utts (0 diffs).
- Effective Whisper WER: **1.726% / 3.346% / 2.535%** (clean / other / combined; CER 0.527 / 1.289 /
  0.902%), vs baseline 1.866 / 3.596 / 2.730% → **−0.140 / −0.250 / −0.195 pp**, edits 2,889 → 2,683.
  `frost.wer`: 1.982 / 3.587 / 2.784% (baseline 2.252 / 3.932 / 3.091%). Fallback: 31 utts (same set,
  unchanged text), 0 empties, 32,995 chunks.
- Refined: 2,470 / 5,559 utts (44.4% utts, 69.0% audio): helped 274 (−388 edits), hurt 133 (+182),
  neutral 2,063 → net −206 edits. Digits gate only 30 utts on Libri; duration ≥ 6 s does the work.
- Timing: full-run wall was host-contended (total RTF 0.2445, streaming-only 0.1902, enc 0.1735,
  final pass 35.0 min = 22.2% wall) — **not** comparable to baseline 0.1460. Clean slices: enc RTF
  0.127–0.135, streaming-only RTF 0.138–0.146. Refinement costs 0.079 RTF of refined audio (0.054
  over all audio). Paired 120-utt alternating check: streaming portion equal within ~3%, total
  smart/off = 0.2256 / 0.1775 = **1.27×**.
- Artifacts: `results/libri_full_bench_smart.json`, `docs/LIBRI_FULL_BENCH_SMART_REPORT.md`,
  checkpoint `%LOCALAPPDATA%\Temp\opencode\full_libri_bench_smart_v1\`, paired check
  `%LOCALAPPDATA%\Temp\opencode\paired_timing_result.json`. Harness now logs RSS, retries on
  transient `MemoryError`, and separates streaming-only vs total RTF.
- Previous full-LibriSpeech baseline below remains the strict streaming + collapse-fallback reference
  (`final_pass=off`, `results/libri_full_bench_fixed.json`).

## 2026-12-19 checkpoint — full LibriSpeech baseline + rollback

**Git head:** `a1786ef` (code baseline `c0027f7`, benchmark results `c6c3419`, ranking doc `a1786ef`)
**Rollback tag:** `checkpoint-full-libri-2026-12-19` (points at this checkpoint commit)
**Repo status:** clean except pre-existing untracked `desktop/` (not part of Frost).

## Current engine defaults (what is shipped in repo)

- State-cached streaming conversion of frozen `Parakeet-TDT-0.6B-v2` int8:
  **U24** (Q=16 core, A=24 lookahead = 1.92 s, L=128, W=128 bounded KV, conv ring buffers,
  subsampling cache, incremental greedy TDT, IOBinding, default exact graph opts
  `linpos_cache + linpos_pt + dw_exact + nomask + pre_nomask`).
- **Normalizer:** block-causal aligned Welford `running` (boundaries 128, 192, 256, 320,
  then every 128 mel frames; zero added latency; flush at finish). `utterance` normalizer
  remains for parity harnesses.
- **Collapse safety:** Z1 tail-cancelled detector + whole-file fallback + zero-output guard
  (non-silent utterance with 0 streaming tokens → whole-file fallback).
- **Final pass:** default `off` in session/CLI, `auto` on live page (collapse or duration ≥ 6 s);
  modes `off|auto|always|smart` (smart = digit OR duration ≥ 6 s; plus collapse/zero-output
  fallback); async `final → refining → final_replace|final_confirm`.
- **ITN view:** `frost.view.itn.itn_view` (number/unit) and `finance_acronym_view` (conservative
  P&L / Q&A / R&D / M&A / S&P / D&A / G&A / SG&A / AT&T allowlist) are display views; committed
  tokens/text are unchanged.
- **Display/UX:** provisional stream M8 default / U8 / Off; structural view (paragraphs/lists/
  headings, exports txt/md/srt/vtt); mic + file upload + waveform; HIGH_PRIORITY_CLASS live server.
- **Tests:** `python -m pytest tests -q` → **159 passed** (~100 s).

## Regression baseline numbers (corrected full LibriSpeech, commit `c6c3419`)

Run: `experiments/full_libri_bench.py`, true chunked streaming (`StatefulParakeetSession.feed_audio`),
U24 defaults, `final_pass=off`, provisional/structure off, threads=2, i3-1115G4, 10.745 h audio.

| Split | n | Audio | Whisper WER (effective) | Whisper CER | frost WER | frost CER | Macro WER | empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test-clean | 2,620 | 5.403 h | **1.866%** | 0.592% | 2.252% | 0.783% | 2.264% | 0 |
| test-other | 2,939 | 5.342 h | **3.596%** | 1.413% | 3.932% | 1.535% | 4.477% | 0 |
| combined | 5,559 | 10.745 h | **2.730%** | 0.996% | 3.091% | 1.153% | 3.434% | 0 |

- Pure streaming (`stream_text`, before collapse fallback): clean 2.436% / other 3.885% /
  combined 3.159% (Whisper).
- Timing: e2e RTF **0.1460** (6.85× real time), enc RTF 0.1339, dec RTF 0.0035, 32,995 chunks,
  chunk p50 161.3 ms / p95 229.2 ms; wall 94.1 min feed (97.7 min incl. load/parse).
- Fallback: 31 utts (`fallback_whole`: 19 clean + 12 other), 32.5 s total; Z1 cancelled 978.
- Pre-fix run (`results/libri_full_bench.json`) was 2.915/6.925 with 48 empty outputs
  (per-frame normalizer bug); kept for provenance only — do **not** use as baseline.

## Saved artifacts for regression / rollback

- `results/libri_full_bench_fixed.json` — complete metrics JSON (corrected).
- `results/libri_full_bench_empty_fallback_diag.json` — pre-fix empty-fallback diagnostic.
- `results/regression/libri_full_bench_v2/{test-clean,test-other}.jsonl.gz` — per-utterance
  refs, effective text, stream_text, timings, alerts, fallback flags (for diff/regression).
- `results/libri_full_bench.json` — pre-fix run summary (provenance only).
- `experiments/full_libri_bench.py` + `experiments/whisper_normalizer/` — reproducible harness.
- `docs/LIBRI_FULL_BENCH_REPORT.md` — full benchmark report + diagnosis.
- `docs/RANKING_AFTER_FULL_LIBRI.md` — honest ranking vs verified open-weight streaming peers.
- `docs/WAVE9_SYNTHESIS.md`, `docs/WAVE10_*.md`, `docs/WAVE11_*.md` — research wave reports/ideas.

## Next-iteration regression check (recommended)

1. `python -m pytest tests -q` (expect ≥151 pass).
2. Quick 90-utterance full-split sample check (identical sample ids as in
   `full_libri_bench_run_v2` checkpoint first/stride rows) — new running-norm baseline should be
   ~2.66 clean / ~2.56 other WER (Whisper) on that sample.
3. Full regression (optional, ~95 min): copy/new ckpt dir, run `experiments/full_libri_bench.py`,
   compare `results/libri_full_bench_fixed.json` and per-utterance outputs with the gz checkpoints.
4. Any code change should preserve or improve the full-set metrics and keep zero empties;
   if exploring optional modes (tail-gated halo, W96, memory stack, EOU+VAD, p110 router),
   keep them opt-in behind flags until validated on full set.

## Rollback

```powershell
git checkout checkpoint-full-libri-2026-12-19
# or any later iteration: git reset --hard checkpoint-full-libri-2026-12-19 (only when intended)
```

## Known limitations at this checkpoint

- Latency: 1.92 s lookahead + 1.28 s chunk; token lag p50/p95 ~2.25/3.05 s — not sub-500 ms tier.
- Memory/startup: ~2.0–2.36 GB RSS, ~7–8 s cold build (cached-ONNX/trimmed-pos/IOBinding stack
  validated to reach ~1.70 GB / ~3 s but not yet integrated).
- Only LibriSpeech full-set tested here; OASR multi-domain not run; no official leaderboard rank.
- 31/5559 utterances use whole-file collapse fallback (effective text differs from pure streaming).
