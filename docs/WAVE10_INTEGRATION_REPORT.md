# Wave-10 P0 Integration Report — exact graph transforms, runtime, Z1 alert, final pass, UI

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-19. Integration cycle for the wave-9 P0 roadmap (`docs/WAVE9_SYNTHESIS.md` §3).
Repo files changed: `frost/stream/stateful_encoder.py`, `experiments/stateful_live_server.py`,
`experiments/stateful_stream_cli.py`, `tests/test_stateful_encoder.py`.

## 1. Exact graph transforms (default `graph_opts`)

`DEFAULT_GRAPH_OPTS = ("linpos_cache", "linpos_pt", "dw_exact", "nomask", "pre_nomask")`
(canonical order; cache filename key already hashes the canonical `graph_opts`).

* `linpos_pt` — the `LinPosCache` prefix model now emits the 24 cached projections directly in the
  pre-transposed layout `[1, 8, 128, T_rel]` (Reshape `[0,-1,8,128]` + Transpose `[0,2,3,1]` inside the
  tiny prefix graph on a cache miss, pure data movement). `_apply_linpos_cache(..., pretranspose=True)`
  wires each layer's rel-pos `MatMul` B input directly to `linear_pos_k` and drops the 24
  `Reshape_3` + `Transpose_3` nodes; the dead shape chains are pruned. Requires `linpos_cache`
  (validated in `_normalize_graph_opts`). Legacy `linpos_cache` without `linpos_pt` keeps the
  `[1, T_rel, 1024]` layout. The encoder validates cache layout vs graph input rank on construction
  and every call.
* `pre_nomask` — `_apply_pre_nomask` removes the 8 `/pre_encode/conv/` mask `Mul` nodes
  (`Mul_7, Mul_9, Mul_13, Mul_15, Mul_17, Mul_21, Mul_23, Mul_25`) by rewiring each output to its
  feature input; the mask builder (Equal/Where/Expand/Less/shape) is pruned. Exact iff
  `length == audio_signal` width; the encoder (`_run_chunk`) and `single_shot_encode` enforce this
  invariant before every call (raise on violation; always satisfied by the module's feeds). Independent
  of `nomask` (attention mask): the mask-capable live graph is
  `("linpos_cache", "linpos_pt", "dw_exact", "pre_nomask")`.
* Node counts (in-memory build, `lookahead_q=16`, 101 inputs / 74 outputs for all linpos variants):
  legacy default `linpos_cache+dw_exact+nomask` 5579 → `+linpos_pt` 5384 → `+pre_nomask` **5007**
  (matches wave-9 report: 5579 → 5384 → 5007); mask-capable live graph 5151 nodes (no `nomask`);
  `onnx.checker` OK for both new graphs. `pre_encode` sub-model 549 → 136 nodes (from report).
* `graph_opts=None`/`False`/`()` keeps the 77-input reference graph. Cache files stay keyed by
  source stat + `lookahead_q` + `graph_opts` hash (new default hash differs from the old default).
* Compatibility: `linpos_pt` and `pre_nomask` are orthogonal to the attention mask, so they work with
  `hide_lookahead_keys=True` (M8) on the mask-capable graph and with `nomask` on the committed graph;
  parity checks cover committed U24, M8/U8 provisional, and both live/CLI graphs.

## 2. Runtime

* `StatefulParakeetEncoder` runs the encoder through ORT **IOBinding** with preallocated,
  double-buffered, `(E, T_total)`-shape-keyed output OrtValues (74 outputs; `encoded_lengths` `[1]`,
  `conv_state_next_k` width `clamp(E+4-Q, 0, 4)`, present KV `[1,8,128,T_total]`/`[1,8,T_total,128]`).
  One IOBinding is reused per buffer slot (`clear_binding_inputs` + rebind; outputs stay bound); an
  LRU of 2 shape keys caps memory; any failure disables IOBinding for that encoder and falls back to
  `session.run` with a warning (`use_iobinding=False` forces the plain path; stats via
  `encoder.iobinding_stats`). Outputs are bit-identical to plain `session.run` (synthetic steady chunk
  and full 18 s streaming utterance).
* Live server sets Windows `HIGH_PRIORITY_CLASS` via `ctypes` (`kernel32.SetPriorityClass`) at startup
  (no-op elsewhere; `--no-high-priority` to skip; info printed/logged). `threads=2` kept; arena/mem_pattern ON.
* Startup/RSS and chunk ms/RTF before/after: see §6.

## 3. Z1 tail-cancelled collapse alert

`CollapseDetector` default (`DetectorConfig.tail_cancel=True`) implements wave-9 **Z1**:
alert provisionally at the FIRST speech-active zero-token chunk after >= 3 prior tokens; any later
speech-active chunk confirms it (state mutates to `confirmed` with `confirmed_chunk`/`confirmed_audio_end_s`);
`finish()` cancels an unconfirmed alert (normal blank tail; copy kept in `cancelled_alert` /
`session.collapse_cancelled_alert`, `StepResult.collapse_cancelled=True`) and then evaluates the finish
trailing-rate belt as before. Legacy `Z_K2` (`zero_run_k=2`) remains available with
`DetectorConfig(tail_cancel=False)` and is used for the display-only provisional detector (a single
blank tail chunk must not abort dim display). Collapse fallback semantics at finish equal legacy Z_K2.

Replay of the saved wave-9 long-pool traces (`stateful_harden/probe_long.json` + `probe_sample.json`,
101 items) through the new detector: Z1 TP 2/2, FP 0/91 speech, 0/8 nonspeech; alerts at
`test-clean_long:1790` chunk 5 (7.68 s) and `known:1455` chunk 7 (10.24 s) vs Z_K2 chunk 6 (8.96 s)
and chunk 8 (11.52 s) — 1.28 s earlier, identical final flags.

Live server: commit events already carry `collapse_alert` on the firing step (now the provisional Z1
alert); a cancelled alert emits `{"type":"collapse_cancel", "alert", "reason":"tail_cancelled"}` before
the normal `final`; a confirmed alert emits the single whole-file `final_replace` (`text_source=
"fallback_whole"`).

## 4. Final pass toggle Off / Auto / Always

`StatefulParakeetSession(..., final_pass="off"|"auto"|"always")` (session/CLI default `"off"`, live/page
default `"auto"`). At `finish()` (audio mode, using the buffered utterance audio → `mel_frontend` →
`single_shot_encode` on the same optimized session/cache → `batch_tdt`, the existing fallback path):

* **Off** — no extra refinement; collapse fallback safety still active.
* **Auto** — refine when the utterance was collapse-flagged OR `audio_s >= 6.0`
  (`FINAL_PASS_AUTO_MIN_DUR_S`); short clean utterances skip (`reason="auto_skip"`).
* **Always** — refine every utterance (audio mode; `feed_mel` mode has no buffered audio →
  `reason="no_audio"`).

A collapse-flagged utterance is refined once by the fallback (`text_source="fallback_whole"`,
`final_pass.reason="collapse_fallback"`, `applied=False`, `refined=True`) and never refined again even
with `final_pass="auto"/"always"`. Final-pass results use `text_source="final_pass_whole"`,
`provisional_text`/`stream_text` keep the streaming transcript, `replaced_provisional` is True only when
text/raw differs (`final_pass.changed`), and the structural view is rebuilt from the timed refined batch-TDT
tokens (so TXT/MD/SRT/VTT exports stay populated) and finalized. `final_pass_stats` records
mode/applied/refined/reason/source/pending/changed/dur_s/auto_min_dur_s/elapsed_s/n_tokens.

Live flow (both mic and file playback; same async path): `finish(defer_refinement=True)` returns the
streaming part immediately; for a non-collapse final pass the worker emits streaming `final`
(`final_pass.pending=true`), then `{"type":"refining","mode","reason","text_source":"final_pass_whole",
"stream_text"}`, runs the refinement in the same worker (SSE stays open), then emits `final_replace`
(`text_source="final_pass_whole"`, `stream_text`, `stream_raw`, `replaced=true`, `changed=true`,
`replaced_commits`, `replaced_tokens`, `final_pass`, rebuilt `structured` + `exports`) if the refined
text differs, or `final_confirm` (`replaced=false`, `changed=false`, provenance updated, exports present)
if identical. Refinement cost at stop is 0.06–0.10 RTF (wave-9 report; ~0.9 s for 12 s audio).
Collapse fallback keeps the single `final_replace` event (no `final`/`refining` first).

CLI: `--final-pass off|auto|always` (default off), summary JSON adds `final_pass`, `final_pass_mode`,
`final_pass_applied`, `final_pass_runs`, `stream_text`, `stream_raw`, `collapse_confirmed`,
`collapse_cancelled`, `collapse_cancelled_alert`, `iobinding`; tokens flagged `streaming_only` whenever a
whole-file transcript was adopted.

## 5. UI / page

* Provisional selector `#provCfg`: `M8` (default) / `U8` / `Off` → `/api/start` `provisional_config`
  (`"Off"` disables dim; `provisional=false` unchanged). The old checkbox was replaced by `Off`.
* Final pass selector `#finalPass`: `off` / `auto` (default) / `always` → `/api/start` `final_pass`.
* Provenance badge `#provenance` (“committed streaming (U24)” / “Final pass — whole-file” /
  “Final pass — whole-file (confirmed)” / “Fallback — whole-file” / refining state) and
  `#streamToggle` / `#streamText` to view the old streaming text after a replacement.
* Page handles `collapse_cancel`, `refining`, `final`, `final_replace` (fallback_whole or
  final_pass_whole), `final_confirm`; structure re-renders from scratch on replacement and exports are
  refreshed from the event (`applyStructured`); mic/file/waveform/structure/exports/token log preserved.
* `node --check` on extracted page script passes.

## 6. Verification results (all on the default path, under heavy_eval.lock)

### 6.1 Full pytest

`python -m pytest tests -q` — **150 passed in 81 s** (full suite; `tests/test_stateful_encoder.py` 46 tests
including 5 new/extended wave-10 test groups: graph-transform static verification, IOBinding parity,
Z1 detector + session cancel/confirm/late-tail/no-false-alarm, final-pass Off/Auto/Always + deferred flow +
no double refine, live worker event flow with fake engine, live-server validation/page). Two bugs were found
and fixed by the locked run: (1) the prefix-model Transpose must take `perm` as an attribute (not a second
input) — this was the `linpos_pt` prefix-session build failure seen by another agent; (2) ORT IOBinding's
output-shape check rejects the partial tail chunk's short `conv_state_next_k` (`Got: 3 Expected: 4` because
the graph output is declared `[1,1024,4]`), so `_run_chunk` uses IOBinding only for `E >= core_q`
(full-window chunks) and the plain `session.run` path for the partial final tail chunk (IOBinding stays
enabled; no fallback warning, parity exact).

### 6.2 Exact graph transforms / bit-exact parity

* Node counts (in-memory build): legacy default (`linpos_cache+dw_exact+nomask`) 5579 → `+linpos_pt` 5384 →
  `+pre_nomask` **5007** (101 in / 74 out); mask-capable live graph 5151 nodes; `onnx.checker` OK on both
  serialized graphs; no `Reshape_3`/`Transpose_3` and no pre-encode mask `Mul`s left; layer-0 `Shape_1` chain pruned.
* SHA-256 parity (`wave10/parity_hashes.py`, one fresh session per graph, threads=2): **490/490 hashes
  identical** for `new_default` vs `old_default` and for `mask_capable` (`linpos_cache+linpos_pt+dw_exact+
  pre_nomask`) vs `old_default` across 5 geometries (steady E=40/past=128/T_total=168, ramp E=24/past=16/T_total=40,
  tail E=13/past=128/T_total=141 with short `conv_state_next_k`, first chunk E=40/past=0, ramp E=40/past=16):
  74 outputs × 5 geometries + 24 `conv_state_next_k` shape records = 490 per comparison.
  Concatenated output SHA prefixes, e.g. steady `66c27549b596e0f5`, ramp `a52452524fb4e6ae` identical across graphs.
* Model tests: `single_shot_patched_bit_exact_golden` (default graph vs original encoder golden, max abs 0.0),
  `streaming_u24_matches_batch_tdt_and_resets`, bounded-KV masked-graph parity, provisional M8/U8 on mask-capable
  graph, `test_linpos_pt_and_pre_nomask_transform_graphs` all pass.
* Z1 trace replay (`wave10/z1_replay.py`, saved long-pool 101 items): Z1 TP 2/2, FP 0/91 speech, 0/8 nonspeech;
  alerts `1790` chunk 5 (7.68 s) and `1455` chunk 7 (10.24 s) vs Z_K2 chunk 6 (8.96 s) / chunk 8 (11.52 s) —
  1.28 s earlier, identical final flags.

### 6.3 IOBinding parity & timing (shared busy box; honest noisy numbers)

* Probe on default graph, 5 s clip: 3 full-window chunks via IOBinding (`calls=3`), 1 partial tail via plain
  `session.run` (`plain_calls=1`), `fallback=0`; frames/tokens/text bit-identical to `use_iobinding=False`;
  final-pass deferred flow and refined text == whole single-shot transcript verified.
* Synthetic steady chunk (E=40, past=128, T_total=168), paired rounds, 74 outputs bit-identical:
  r0 plain 160.42 ms mean (med 152.18) vs IO 155.24 ms (154.16) → −3.2% mean; r1 150.93 vs 148.72 → −1.5%;
  r2 155.44 vs 191.55 → +23.2% (host burst/contention). Real 18 s clip (running norm, 15 chunks: 14 IO + 1 tail plain):
  r0 plain 188.66 ms mean / enc RTF 0.1572 vs IO 158.37 ms / 0.1320 (−16.0%, frames/tokens/text identical);
  r1 plain 141.81 ms / 0.1182 vs IO 153.93 ms / 0.1283 (+8.5%). Host contention was large (same plain config
  varied 142–189 ms mean across rounds), so the deltas are within noise; wave-9 measured −8–10% with prebound
  inputs+outputs and −3.6% with per-call rebound — our path prebinds outputs and rebounds inputs per call, so
  expect a few percent on a quiet box. Parity is exact in every run.
* Live server path (3.1 s clip, M8 provisional on, default mask-capable graph): committed chunks enc ms
  [147.8, 90.5, 47.3], mean 98.6 ms, p95 146.1 ms, enc RTF 0.092, e2e 0.095. HIGH_PRIORITY_CLASS set
  (previous 32 = NORMAL_PRIORITY_CLASS → current 128 = HIGH_PRIORITY_CLASS, `set=True`).

### 6.4 Startup / RSS

* Cold default build+warm (fresh process, `startup_default.json`): build 24.6 s under contention (9.1–9.7 s in
  quieter probes); RSS 32 MB → 1971 MB after build → 1988 MB after first chunk; peak working set 2735 MB.
* Cold mask-capable live graph (10.7 s; live server engine-ready log line 8.2 s): RSS after build 1973 MB,
  after first chunk 1988 MB, peak 2895 MB.
* Live headless server smoke: process ready 15.6 s after launch, RSS 2035 MB, engine ready 8.2 s,
  graph_opts `('linpos_cache','linpos_pt','dw_exact','pre_nomask')`.
* LinPosCache pretransposed pinned entry T=40 = 7.8 MB (same nbytes as 3-D layout); steady memory ~67 MB IO slots
  (2 keys × double buffer LRU, up to ~123 MB including a tail key).

### 6.5 CLI smoke (`experiments/stateful_stream_cli.py`, 3.1 s / 7.0 s wav slices)

* `ref_off` (running norm, default graph `linpos_cache+linpos_pt+dw_exact+nomask+pre_nomask`, structure on, final
  pass default off): text "This one brand is finally fixing the biggest TV problem." — identical to provisional
  M8 and U8 runs on the mask-capable graph (text, raw, tokens, chunk token counts, structure blocks/exports all
  equal); enc RTF 0.099 / 0.124 (M8) / 0.138 (U8), chunk enc mean 102.5 / 127.8 / 143.0 ms.
* `--norm utterance` off vs `--final-pass always` on 3.1 s: streaming "…biggest T V problem." == refined
  (single-shot) text; `text_source=final_pass_whole`, `final_pass_runs=1`, `fallback_runs=1`, `stream_text`
  kept, structure rebuilt from timed refined tokens (`validation.ok`, `tail_raw=""`), exports txt/md/srt/vtt
  written and validated (txt == refined text, SRT has cues, VTT starts WEBVTT). Running norm + always gives
  "…T V problem." (changed from streaming "TV"), enc RTF 0.105.
* `--final-pass auto` on 3.1 s: `auto_skip`, no refinement (text == streaming). `--final-pass auto` on 7.0 s
  (utterance norm): `auto_duration`, applied, `dur_s=7.0`, refined transcript, structure valid.

### 6.6 Live headless smoke (server subprocess + HTTP/SSE)

* Page served includes `#provCfg` (M8/U8/Off), `#finalPass` (off/auto selected/always), `#provenance`,
  `#streamToggle`; `/api/start` rejects bad `final_pass`, bad `provisional_config`, U16 (400).
* Session A (M8, final_pass off, 3.1 s): events `started, provisional_update, commit×3, final, done`;
  started `graph_opts=["linpos_cache","linpos_pt","dw_exact","pre_nomask"]`; final `text_source=streaming`,
  `final_pass.reason=off`; structured finalized, exports `{txt,md,srt,vtt}` valid; text equals CLI ref.
* Session B (U8, final_pass always, 3.1 s): `started, provisional_update, commit×3, final, refining,
  final_replace, done` — streaming `final` first (`final_pass.pending=true`), then `refining` (`reason=always`,
  `stream_text` old text), then `final_replace` (`text_source=final_pass_whole`, `text="…T V problem."`,
  `stream_text="…TV problem."`, `replaced=true`, `changed=true`, `replaced_commits=3`, `fallback_elapsed_s=0.159`,
  `refine_wall_s=0.172`, rebuilt structured/exports valid); equals CLI always-running text.
* Session C (provisional_config Off, final_pass auto, 3.1 s): no provisional_update; `final` only with
  `final_pass.reason=auto_skip`.
* Session D (7.0 s, utterance norm, provisional Off, final_pass auto): `… commit×6, final, refining (auto_duration),
  final_replace, done`; final_pass auto/auto_duration/applied, dur 7.0 s, refinement 0.295 s, 35 refined tokens,
  exports valid; equals CLI auto_7s text.

## 7. Caveats

* **Z1 on causal running-normalized live audio**: on the 18 s TV slice with causal `running` normalization, chunk 4
  (audio 5.12–6.4 s) emits 0 tokens while speech-active and chunk 5 resumes speech, so Z1 fires at chunk 4 and is
  confirmed at chunk 5 → collapse fallback (whole-file refinement once at finish; text is the whole-file transcript).
  Under utterance normalization (and the saved 101-item probe pool) this does not happen (final chunk only →
  cancelled; FP 0/91 + 0/8). This is the specified Z1 rule ("keep alert if later speech-active chunks occur"); it
  makes live running-norm slightly more eager to refine via the fallback path (quality is preserved/improved by the
  whole-file pass, but the event is `final_replace/fallback_whole` rather than `final`). Legacy Z_K2 remains
  available with `DetectorConfig(tail_cancel=False)` and is still used for the display-only provisional detector
  (so a single blank tail chunk never aborts the dim stream).
* IOBinding is used for chunks with `E >= core_q`; the partial final tail chunk (E < core_q) uses plain
  `session.run` because ORT's IOBinding output-shape check rejects the short `conv_state_next_k` against the
  graph's declared `[1,1024,4]` output shape. Inputs are rebound per call (`clear_binding_inputs`); outputs are
  preallocated double-buffered OrtValues keyed by `(E, T_total)` with a 2-key LRU.
* Shared-box timing noise is ±15–35%; IOBinding deltas measured here are within noise (parity exact). Wave-9
  quiet-window numbers (−8–10% prebound, −3.6% per-call rebound) remain the reference.
* Final pass is not monotone per utterance (wave-9: 2/90 slightly worse); the 6.0 s auto threshold is in-sample.
  `feed_mel` sessions have no buffered audio → `no_audio` (no refinement). Refinement at stop costs 0.06–0.10 RTF
  (0.159 s for 3.1 s, 0.295 s for 7 s in the live smoke), runs in the worker thread after the streaming `final`.
* Session/CLI default `final_pass="off"` (reference behavior); the live server and page default `"auto"`.
  `graph_opts` canonical order is fixed; `linpos_pt` requires `linpos_cache` (ValueError otherwise).

## 8. How to toggle

* Encoder/session: `StatefulParakeetSession(..., final_pass="off"|"auto"|"always")`,
  `from_pretrained(..., graph_opts=DEFAULT_GRAPH_OPTS, final_pass=...)`; encoder
  `StatefulParakeetEncoder(..., use_iobinding=False)` for plain `session.run`. Reference graph:
  `graph_opts=None`. Legacy graph: `graph_opts=("linpos_cache","dw_exact","nomask")`. Mask-capable:
  `graph_opts=("linpos_cache","linpos_pt","dw_exact","pre_nomask")`.
* CLI: `--final-pass off|auto|always` (default off), `--provisional --provisional-config M8|U8`,
  `--graph-opts ...`, `--structure --export-format all --export-out DIR`.
* Live server: page selectors Provisional (M8/U8/Off) and Final pass (Off/Auto/Always); API `/api/start`
  fields `provisional` (bool), `provisional_config` ("M8"|"U8"|"Off"), `final_pass` ("off"|"auto"|"always");
  `--graph-opts` default `linpos_cache+linpos_pt+dw_exact+pre_nomask`; `--no-high-priority` to skip
  HIGH_PRIORITY_CLASS; `--threads 2` unchanged.

