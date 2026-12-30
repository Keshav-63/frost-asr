# Exp 1.2 (M2-S2) — Minimum-Phase DWConv Harness

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

Date: 2026-12-23
Status: **implementation + static weight surgery + pure tests complete; ORT accuracy arms NOT run**.

## Files created

- `experiments/exp12_minphase_dwconv.py` — pure DSP, exact quant/dequant, static ONNX weight/padding surgery, variant builder, and the later resumable ORT driver.
- `tests/test_exp12_minphase.py` — 22 pure tests. Run result: **`22 passed`**.
- `%LOCALAPPDATA%\Temp\opencode\wave16\exp12_harness.md` — this report.
- `%LOCALAPPDATA%\Temp\opencode\wave16\models\` — four encoder arm variants + manifest + one shared source copy.
- No existing tracked file was edited. No ORT session/model inference was run. `heavy_eval.lock` was not acquired. No git commit/push.

## Variant outputs

Directory: `C:\Users\Keshav suthar\AppData\Local\Temp\opencode\wave16\models`

| Arm | File | Approx size | SHA-256 |
|---|---|---:|---|
| a naive truncation | `encoder_arm_a_q16_dw_exact.onnx` | 42.55 MiB | `bdae5108a10eeaa869f9ed6d4784c1aaccda262d0a20c94b8fc6d1c212f36821` |
| b fold | `encoder_arm_b_q16_dw_exact.onnx` | 42.55 MiB | `07d0f2e2af02b93e6496f54ba4f0afbec795af7b9a4538baa42097583c353d2e` |
| c min-phase | `encoder_arm_c_q16_dw_exact.onnx` | 42.55 MiB | `18ecbe4fa781223beefd0098098f4ad4e5b1c587b9b83f86170858ec871a6db2` |
| d hybrid | `encoder_arm_d_q16_dw_exact.onnx` | 42.54 MiB | `b54d9ed56174a0e373a0e8885997624d037bcdd734bb959d507cecd379d7288f` |
| shared immutable weights | `encoder_source_external.int8.onnx` | 622.06 MiB | equals source encoder |
| manifest | `exp12_models_manifest.json` | 37 KB | — |

The source encoder SHA-256 is `92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b` (matches Step 0.4). On-disk free space after building was `4.274 GiB`.

**Important:** `encoder_source_external.int8.onnx` is a regular-file copy of the source ONNX inside the temp model directory. The ~608 MB of unchanged large initializers in each small variant are ONNX external-data byte-span references into this one shared file. Keep it beside the four variants. The modified DWConv tensors are inline in each variant. This avoided four ~653 MB duplicates under the tight concurrent disk budget and avoided ONNX's rejection of parent-escape/hard-linked external data.

## Implementation decisions

### DSP

- `to_min_phase_fir(h, n_fft=512)` follows the plan's real-cepstrum causal lifter exactly: magnitude floor `1e-8`, full-FFT real cepstrum, causal lifter (`win[0]=1`, `win[1:N/2]=2`, `win[N/2]=1`), length-K truncation, original-L2-energy rescaling, dtype preservation, and explicit INFO logging on source-center/first-tap sign mismatch without flipping polarity.
- `naive_truncate` (arm_a) returns centered indices `0..4` (offsets `-4..0`).
- `energy_preserving_fold` (arm_b) implements `h_fold[4-k]=h[4-k]+h[4+k]` for `k=1..4`. It preserves kernel sum/DC exactly, not L2 norm in general; no hidden renormalization was added.
- Arm_c transforms every channel independently. Since ONNX cross-correlation index `j` reads offset `j-8`, the current-to-past minimum-phase FIR `h_mp[0..8]` is reversed before storage: `onnx_taps[j] = h_mp[8-j]`.
- Arm_a/b's five remaining taps are right-aligned into causal ONNX indices `4..8`, preserving their original `-4..0` offsets.
- Arm_d used `results/wave16_erf_alpha.json` directly (`source_used=True`): selected layers **`[0, 22, 23]`** (all other 21 layers kept on the stock centered `-4..+4` conv and 4-frame state). Recomputed future shares match the JSON.
- Min-phase spectrum error is finite due to the plan's 512-point cepstrum, K=9 truncation, and L2 rescale. Across actual model channels, arm_c's worst peak-scaled magnitude error was 13.37% and energy error was `<4e-16`; arm_d's worst selected-layer error was 10.14%. Sign-polarity mismatches: arm_c 10,870 channels, arm_d 944 channels. These are risk diagnostics for the later KILL gate, not WER measurements.

### Causal graph geometry

- Arms a/b/c: all 24 layers use 8 left-history frames, zero right padding, and a Slice state `[Q : Q+8]`; single-shot and chunked paths start with zero 8-frame history. Thus no DWConv tap reads a future frame.
- Arm_d: selected layers use the 8-history causal geometry; unselected layers remain stock 4-left/4-right centered.
- The stock `StatefulParakeetEncoder` preallocator hard-codes 4-tap states, so the driver supplies `Exp12StatefulEncoder`, a plain-`session.run` subclass supporting mixed 8/4-frame states. The graph itself still uses `dw_exact`.
- `pre_encode` subsampling was intentionally left unchanged (this experiment targets only the 24 K=9 DWConv kernels).

### Quantization path

- Source ConvInteger weights are extracted per layer with the exact stored scale and zero point (scalar or channel-axis-0), supporting uint8/int8.
- `dequantize` is float64 exact affine dequantization; `requantize` uses round-to-nearest-even and clipping and is tested for uint8/int8 per-tensor/per-channel round-trip.
- Variants use the **`dw_exact` float-Conv path**, not second-stage int8 requantization. Each transformed physical kernel is stored inline as float32 `gopt/dw/<layer>/w_adj = transformed_kernel / stored_weight_scale`; the graph's existing `activation_scale * weight_scale` Mul then restores physical scale. Activation DQL, bias, scale chain, attention, decoder, and joiner are unchanged. This avoids a lossy second quantization of the DSP result.
- Variants were built with graph options `("dw_exact", "pre_nomask")` (mask-capable, no linpos dependency), Q=16, 77 inputs / 74 outputs, and validated by path-based `onnx.checker.check_model`.

### Later ORT driver

- `Exp12StatefulEncoder` implements per-query causal attention `q - L <= k <= q + A` (`L=128`, `W=128`, `Q=16`) for `A in {0,2,4,6}`. `A=0` is strictly current/past attention. This is true per-row right lookahead, not whole-chunk visibility.
- Stock offline attention is `Exp12StatefulEncoder`-independent: one whole-utterance `exp12_single_shot_encode` call (all-False mask, zero 8/4 conv states) followed by `se.batch_tdt`.
- Inputs and WER use `experiments/exp1a_lookahead.py` loaders (`libri90` + `canaries`, expected 102 utterances per condition) and Whisper-proxy `wer_counts`; causal rows reuse `exp2e_negative_control.run_direct` for the normalizer, `IncrementalTDT`, and collapse detection. Running normalization is aligned to Q16/A.
- The full protocol is 4 arms × 4 A values × 2 attention modes × 102 utterances = **3,264 rows**, holding `HeavyLock` for all ORT sessions/evals, checkpointing every row with resume.
- Output: `results/wave16_exp12_minphase.json`, including per-condition Libri90/canaries WER and collapses, `pass_gate`, `kill_gate`, `pass_comparisons`, `full_protocol_complete`, `gate_verdict`.
- PASS: a complete-protocol `arm_c` or `arm_d` at causal A=4 or A=6 cuts Libri90 WER by `>=3.0 pp` vs arm_a naive truncation, `>=1.0 pp` vs arm_b, and has `0` new canary collapses (new relative to arm_a at the same A/mask).
- KILL: arm_c or arm_d full-offline-attention Libri90 WER `>15%` for any completed A condition.
- No fallback, rescue, or final pass is enabled. Decoder/joiner/tokens come from stock `models-native/parakeet06b-v2`; only the encoder variants swap.

## Exact commands

### Verification (already run)

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
python -m py_compile experiments/exp12_minphase_dwconv.py tests/test_exp12_minphase.py
python -m pytest -q tests/test_exp12_minphase.py
```

Result: `22 passed` (py_compile exit 0).

### Static rebuild (already run; no ORT, no lock)

```powershell
python experiments/exp12_minphase_dwconv.py build-models --overwrite
```

Drop `--overwrite` on a clean directory. The builder refuses to write under `models-native`, preflights the 2 GiB disk floor, and writes `exp12_models_manifest.json`. Do not run `--overwrite` while an eval holds the variants; rebuilding replaces them.

### Later ORT evaluation (NOT run in this task)

```powershell
cd "C:\Users\Keshav suthar\Desktop\frost-asr"
python experiments/exp12_minphase_dwconv.py eval `
  --datasets libri90,canaries `
  --arms arm_a,arm_b,arm_c,arm_d `
  --lookahead 0,2,4,6 `
  --attention causal,offline `
  --threads 2 `
  --out-json results/wave16_exp12_minphase.json `
  --ckpt-dir "$env:LOCALAPPDATA\Temp\opencode\wave16\exp12_minphase_ckpt"
```

Resume after interruption: rerun the identical command; the checkpoint signature rejects a mismatched dataset/arm/config, and completed row IDs are skipped. Use a fresh `--ckpt-dir` if deliberately changing the protocol. The driver acquires `HeavyLock`, imports ORT only inside the lock, default model dir is `models-native\parakeet06b-v2` for stock decoder/joiner/tokens, and default variant dir is `%LOCALAPPDATA%\Temp\opencode\wave16\models`. A smaller smoke subset can use `--limit` or a subset of arms/A/attention, but `gate_verdict` stays `INCOMPLETE` unless the full 4×4×2×102 protocol is complete (except KILL can trigger once a candidate offline condition is complete and >15%).
