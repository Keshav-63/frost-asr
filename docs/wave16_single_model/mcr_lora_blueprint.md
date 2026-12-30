# Phase 5 MCR-TDT LoRA blueprint and cloud launch gate

> **Historical record.** This page describes an earlier stage and is kept for provenance, not current defaults. Start with `README.md` and `docs/CHECKPOINT_STATE.md` at the repository root.

**Status on 2026-12-23: code + CPU reference tests only. No training, checkpoint
download, GPU inference, ONNX export, `heavy_eval.lock`, commit, or push was
performed.** This is the fenced deliverable for
`docs/FROST_REALTIME_LIVE_ASR_MASTER_PLAN.md`, Phase 5 / M4.

Files:

- `experiments/train_mcr_tdt_lora.py`
- `experiments/configs/mcr_tdt_lora_example.yaml`
- `tests/test_mcr_lora_dryrun.py`

## 1. Source fidelity: paper, model card, and FROST adaptation

Primary sources actually read:

1. [Andrusenko et al., *Reducing the Offline-Streaming Gap for Unified ASR
   Transducer with Consistency Regularization*, arXiv:2604.19079](https://arxiv.org/html/2604.19079).
2. [NVIDIA `parakeet-unified-en-0.6b` model card](https://huggingface.co/nvidia/parakeet-unified-en-0.6b/blob/main/README.md).
3. [NeMo Speech source at `fa60262c18fc7a41f70626ddc7c88ab05da1c644`](https://github.com/NVIDIA-NeMo/Speech/tree/fa60262c18fc7a41f70626ddc7c88ab05da1c644),
   including `conformer_encoder.py`, `conformer_modules.py`, `rnnt_models.py`,
   `rnnt.py`, and `rnnt_consistency.py`.

The paper confirms:

- Chunk-limited attention uses left `L`, current chunk `C`, and right `R`.
  Queries attend to the current chunk, `L` frames before it, and at most `R`
  frames after its boundary.
- Dynamic Chunk Convolution prevents the convolution train/inference mismatch
  across chunk boundaries while retaining useful within-chunk future context.
- Dual-mode training runs offline and streaming modes of **one shared model**
  on the same input and combines both RNNT losses. MCR-RNNT uses full
  `[B,T,U+1,V]` joint-logit KL, normalized over valid lattice positions. The
  paper describes a memory-efficient Triton implementation and evaluates
  directional and symmetric KL.
- Its published training menu is **not** the FROST menu: `L=[70]`,
  `C=[1,2,7,13]`, and `R=[0,1,2,3,5,7,13,26]` after ×8 subsampling. Its XL
  experiment used about 600M parameters, 280k hours, 300k steps, LR `5e-4`, and
  cosine annealing. Those are paper facts, not this script's defaults.
- The model card says all parameters, including the **non-causal ×8
  subsampling frontend**, are shared between offline and streaming modes.

The following are **plan-sourced FROST adaptations**, not claims about the
paper's exact experiment:

- Start from frozen offline `nvidia/parakeet-tdt-0.6b-v2`; use a separate
  frozen teacher and converted student rather than only two passes of one
  shared RNNT model.
- Keep TDT (`V=1030 = 1024 tokens + blank + 5 duration outputs`) and add the
  encoder cosine term. The inspected NeMo `ConsistencyRNNTLoss` explicitly
  rejects extra TDT outputs in the generic `_compute_losses` consistency path,
  so this script implements full TDT joint KL itself.
- Sample `Q={2,4,7,14}`, `R={0,1,2,4,6}`, `L={70,128}`, with independent 20%
  full-offline microbatches.
- Use `lambda_enc=2`, `lambda_kd=1`, `T=1.5`, LR `2e-4`, 10% warmup, cosine
  decay, bf16, and gradient clipping 1.0. `T^2` KD rescaling is enabled and
  identified in YAML as a standard-KD implementation choice.
- Train LoRA plus DWConv/norms and optionally the frontend/joint; run 10k–30k
  steps on LibriSpeech 960h and optionally use teacher pseudo-labels.

At ×8, one encoder frame is 80 ms. The paper's theoretical chunk latency is
`80*(Q+R)` ms. Any shared non-causal pre-encode lookahead is separate and must
be included in end-to-end lag measurements rather than hidden by that formula.

## 2. What is implemented

| Area | Implementation | Local evidence / remaining qualification |
|---|---|---|
| Mode sampling | Independent per microbatch; exact 20% Bernoulli offline probability; plan Q/R/L menus | **14 passed, 1 skipped** focused tests, including 20,000-draw statistics |
| Attention | NeMo `chunked_limited_with_rc`; allow window `[cQ-L, cQ+Q-1+R]`, padding-aware | NumPy exhaustive geometry tests; NeMo forward still needs GPU smoke |
| All 24 DWConvs | State-dict-compatible K=9 replacement; offline original, dynamic-chunk, or causal mode | Naive and packed NumPy parity tests; optional Torch parity test skipped because Torch is absent |
| Packed Torch DCConv | Differentiable gather + grouped `conv1d`; left history retained, future at/after chunk end zeroed | Packing geometry is NumPy-tested; actual Torch kernels/autograd need cloud smoke |
| LoRA | `r=32`, `alpha=64`, zero-initialized B; q/k/v/out and both Macaron FFN pairs | Merge math and dense forward tested in NumPy |
| PEFT set | Frozen base; DWConv + encoder LayerNorm/BatchNorm trainable; optional pre_encode and last-N-step joint | Structural preflight checks 24 layers and 96/144 adapters; custom causal pre_encode cannot yet be serialized to merged `.nemo` and requires `merge_at_end: false` |
| Teacher/student | Frozen eval bf16/fp16 teacher; student keeps fp32 master weights and autocasts forward | No model was loaded locally |
| Loss | Scalar NeMo TDT task loss + valid-position encoder cosine + full TDT joint KL(teacher‖student) | NumPy scalar/masking/identity/manual-KL tests; real TDT kernel needs GPU validation |
| KD memory | Valid positions indexed in chunks; no full extra log-softmax allocation | Full joint tensors required by the non-fused TDT task loss still dominate memory |
| Data | Native NeMo JSONL/Lhotse loaders, duration filtering, shared spec-augment features, resume/log/checkpoints | LibriSpeech manifests are user-supplied; loader integration not run locally |
| Pseudo-labels | Offline teacher transcription prepass for missing or all text | Never runs in DataLoader workers; requires GPU validation |
| Optimization | AdamW, cosine/10% warmup, bf16/fp16/fp32, fp16 GradScaler, clipping, accumulation, optional joint unfreeze | T4 should use fp16; training loop not run |
| Merge | `W += (alpha/r) B@A`, then remove every adapter and optionally save `.nemo` | NumPy identity verified; NeMo save/reload and fp32 pre/post-merge parity remain |
| INT8 | Real `onnxruntime.quantization.quantize_dynamic(...QInt8, per_channel=True)` helper | No input graph exists yet, so quantization was not executed |
| Streaming ONNX | **Explicit stub** that writes `export_manifest.json` then raises `NotImplementedError` | No fake ONNX or parity claim |
| Dry-run | 24-layer tiny model, LoRA, joint logits and all three losses on random CPU tensors | NumPy run passed; Torch CPU/autograd path available when Torch is installed |

### Parameter-count clarification

The plan's `~12–16M` LoRA estimate is approximate. FastConformer has **two**
Macaron FFNs. For the expected `d_model=1024`, `d_ff=4096`, `r=32` geometry:

- q/k/v/out across 24 layers: `6,291,456` LoRA parameters;
- both FFNs across 24 layers: `15,728,640`;
- total LoRA: **`22,020,096`** before DWConv/norm/frontend parameters.

The 24 K=9 DWConv kernel tensors at width 1024 contain exactly `221,184`
weights, excluding their `24,576` biases. The script prints the actual loaded
model count and never forces the estimate to match. This broader PEFT set can
exceed the plan's approximate `1.5–2.5%` trainable fraction.

## 3. Locally verified environment vs required cloud pin

### Observed on the delivery machine (metadata/import checks only)

| Component | Observed |
|---|---|
| Python | 3.11.4 |
| NumPy | 2.4.6 |
| PyYAML | 6.0.3 |
| pytest | 8.3.4 |
| Lightning | 2.5.4 (**too old for the source-pinned NeMo below**) |
| ONNX Runtime | 1.22.0, also the repository's explicit pin |
| ONNX | 1.23.2 |
| PyTorch | **not installed** |
| NeMo | **not installed** |

The CPU dry-run therefore uses NumPy. The optional Torch parity test is the one
skipped test. `py_compile` succeeded for the script and tests.

### Source-verified cloud requirements — still required to pin/smoke-test

The inspected NeMo commit reports version **3.1.0** and its `pyproject.toml`
requires:

- Python **>=3.12**;
- PyTorch **>=2.7.0**;
- Lightning and pytorch-lightning **>=2.6.6,<2.7**;
- its `cu12` extra selects **PyTorch 2.11.0+cu129**; its `cu13` extra selects
  PyTorch 2.12.0+cu132;
- ASR dependencies including SoundFile, Lhotse 2.0.1, librosa, and SciPy.

This pins the **source and declared dependency ranges**, not a verified binary
stack. No NeMo/Torch wheel was installed or executed here. Binary compatibility
with each cloud GPU, the Parakeet v2 checkpoint, and the TDT loss backend must
be proven in the cloud preflight. In particular, do not assume a future Torch
wheel supports T4 merely because installation succeeds: run the CUDA smoke
below. T4 also lacks native bf16; set `runtime.precision: fp16`.

## 4. Exact cloud procedure

### 4.1 Instance, time, and budget

Use **one** of T4 16 GB, L4 24 GB, A10G 24 GB, or A100 40/80 GB. Do not start on
the FROST laptop. The plan's estimate is **4–12 GPU-hours and about $3–15**,
primarily for L4/A10G/A100; these are targets, not measured quotes or runtime
guarantees. T4 is a compatibility/OOM-risk fallback and may be slower. Check
the provider's current hourly price and stop conditions before launch.

Start with batch size 1 and 20 s maximum duration. If memory is tight, reduce
`max_duration` before increasing gradient accumulation. Activation
checkpointing and fused TDT-KD are not implemented in this deliverable. Run a
100-step timing/memory pilot before committing to 10k–30k steps.

### 4.2 Create the source-pinned environment (Linux)

The following commands encode the inspected source requirements; they have
**not been executed in this session**. Use a CUDA-capable Python 3.12 host or
container with the NVIDIA driver already working.

```bash
cd /path/to/frost-asr
python3.12 -m pip install --user uv
git clone https://github.com/NVIDIA-NeMo/Speech.git .deps/NeMo-Speech
git -C .deps/NeMo-Speech checkout fa60262c18fc7a41f70626ddc7c88ab05da1c644
uv venv --python 3.12 .venv-mcr
uv pip install --python .venv-mcr/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  '.deps/NeMo-Speech[asr,cu12]'
uv pip install --python .venv-mcr/bin/python \
  'numpy==2.4.6' 'pyyaml==6.0.3' 'pytest==8.3.4' \
  'onnxruntime==1.22.0' 'onnx==1.23.2'
source .venv-mcr/bin/activate
uv pip freeze --python .venv-mcr/bin/python | tee results/wave16_mcr_environment_freeze.txt
```

If `uv` does not honor the checkout's Torch source in the selected version,
install `torch==2.11.0+cu129` from the shown PyTorch index first, then install
NeMo with its `cu12` extra. Do not silently replace the source pin with an
uninspected NeMo release. If a different release is required for a T4 driver,
repeat the API/source review and record that new commit before training.

Place the already-authorized `parakeet-tdt-0.6b-v2.nemo` at
`/models/parakeet-tdt-0.6b-v2.nemo` and set `model.local_path` to it. This is
preferable to a mutable Hub lookup. The script only calls `from_pretrained`
when `local_path` is null and the real command is explicitly invoked.

### 4.3 CPU/reference and CUDA preflight

```bash
cd /path/to/frost-asr
python -m pytest -q tests/test_mcr_lora_dryrun.py
python experiments/train_mcr_tdt_lora.py \
  --config experiments/configs/mcr_tdt_lora_example.yaml --dry-run
python - <<'PY'
import torch, nemo
print('nemo', nemo.__version__)
print('torch', torch.__version__, 'cuda', torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.randn(1024, 1024, device='cuda')
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all()
print('CUDA matmul smoke: PASS')
PY
```

With Torch installed, `--dry-run` builds the tiny Torch model and performs a
CPU backward smoke. `--dry-run --numpy-only` remains available for the reference
path. Neither dry-run loads NeMo or a checkpoint.

### 4.4 Configure data and fence

Edit a **copy** of the example YAML:

```yaml
runtime:
  phase5_opt_in: true       # only after explicit user/cloud approval
  precision: bf16           # L4/A10G/A100; use fp16 on T4
model:
  local_path: /models/parakeet-tdt-0.6b-v2.nemo
data:
  train_manifests:
    - /data/librispeech/train-clean-100.jsonl
    - /data/librispeech/train-clean-360.jsonl
    - /data/librispeech/train-other-500.jsonl
  validation_manifests:
    - /data/librispeech/dev-clean.jsonl
    - /data/librispeech/dev-other.jsonl
```

Each JSONL row needs `audio_filepath`, `text` (unless pseudo-labeling), and
normally `duration`. Keep `Libri90`, `long-27`, TV, canaries, OASR, and AA
evaluation data out of train/validation and pseudo-label selection. Set
`teacher_pseudo_labels: true` only for an intentional teacher-transcription
prepass; `pseudo_label_only_missing: false` replaces every reference transcript.

### 4.5 One-batch contract smoke, pilot, and full launch

Before the pilot, run the real entry point with `max_steps: 1`,
`checkpoint_every_steps: 1`, `validate_every_steps: 1`, and one small train
manifest. This checks checkpoint loading, 24×K=9 discovery, `V=1030`, five TDT
extra outputs, native mask behavior, TDT loss, backward, and checkpoint writing.
Inspect the logged PEFT report and peak memory. Then run 100 steps and measure
seconds/step, offline fraction, loss curves, and actual cost/hour.

```bash
export CUDA_VISIBLE_DEVICES=0
python experiments/train_mcr_tdt_lora.py --config /path/to/phase5_cloud.yaml \
  2>&1 | tee results/wave16_mcr_train_console.log
```

Resume only from a trusted FROST checkpoint:

```bash
python experiments/train_mcr_tdt_lora.py --config /path/to/phase5_cloud.yaml \
  --resume results/wave16_mcr_tdt_lora/last.pt
```

Merge without another training run:

```bash
python experiments/train_mcr_tdt_lora.py --config /path/to/phase5_cloud.yaml \
  --merge-only results/wave16_mcr_tdt_lora/last.pt \
  --output-nemo results/wave16_mcr_tdt_lora/parakeet_tdt_mcr_merged.nemo
```

`runtime.phase5_opt_in` is not required for `--merge-only`, but loading the base
checkpoint is. Prove pre/post-merge outputs on fixed real batches and save/reload
the `.nemo` before export work.

## 5. Export boundary and single-model OASR/AA checklist

`export_single_streaming_onnx()` deliberately stops. Merged `.nemo` saving is
supported only for the default shared non-causal frontend; the optional custom
causal frontend has a different contract from NeMo's built-in causal padding and
is refused rather than silently changing after reload. The remaining work is not
a generic `torch.onnx.export` call: it must define 24-layer attention/conv cache
IO, ragged tails, TDT decoder/joiner state, dynamic shapes, and exact eager vs
stateful parity. After real FP32 graphs exist, call
`dynamic_quantize_int8()` for each component or set `export.onnx_dir` to invoke
the documented stub and manifest.

The script's `SINGLE_MODEL_VERIFICATION_CHECKLIST` is also written into
`export_manifest.json`. The release gate is:

- [ ] No `LoRALinear` remains; the logged 144 adapters (96 without FFNs) were
      merged, and fixed-input pre/post-merge outputs agree within the declared
      fp32 tolerance.
- [ ] Inference loads **only** the merged 0.6B student: no teacher, external
      LM, rescuer, second ASR, or auxiliary neural model.
- [ ] Encoder, decoder, joiner, and every cache originate from that same merged
      checkpoint; record SHA256 for all graphs/config/vocab files.
- [ ] All 24 K=9 dynamic DWConvs match eager vs cache output, including `Q<K`
      and ragged final chunks.
- [ ] Every plan `Q/R/L` combination passes attention/cache parity; no future
      key is visible beyond `cQ+Q-1+R`.
- [ ] Offline mode still passes; shared non-causal ×8 pre-encode lag is
      reported separately from `80*(Q+R)` ms.
- [ ] Cache reset, zero audio, long-form tails, and cross-utterance isolation
      pass without leaked tokens/state.
- [ ] Dynamic INT8 is compared with merged FP32 on identical inputs; no hidden
      FP32 fallback is included in reported RTF.
- [ ] Untouched `Libri90 + long-27 + TV + canaries`, then full LibriSpeech,
      are measured before claiming accuracy.
- [ ] Plan targets are measured, not assumed: OASR 8-dataset average offline
      `<=6.1%`, 560 ms streaming `<=6.5%`, 160 ms streaming `<=7.3%`.
- [ ] AA-WER Streaming passes with the exact single-model artifact and declared
      normalization; report every dataset/failure, not only an average.
- [ ] On `i3-1115G4`, paced 1.0× live audio measures RTF `<=0.16` and the word
      lag target at threads 1 and 2, with RSS, TTFT, p50, and p95 recorded.
- [ ] Actual combined INT8 bytes are reported (`~622 MB` is a plan target), and
      OASR/AA single-model eligibility is reviewed with no fallback path.

For unambiguous latency reports, name `(Q,R,L)`, not just milliseconds:
`(Q=2,R=0)` is 160 ms and `(Q=7,R=0)` is 560 ms by the paper's formula.

## 6. What remains for the GPU run

1. Pin and execute the NeMo 3.1.0/Torch CUDA environment; verify T4 support if
   selected and use fp16 there.
2. Load the real v2 checkpoint; validate 24 layers, 144 LoRA adapters, actual
   trainable count, 1030 joint outputs, and five TDT duration outputs.
3. Run one real teacher/student forward/backward for every Q (including `Q<K`),
   ragged lengths, and offline mode. Run the optional Torch parity test and
   Torch CPU dry-run too.
4. Validate TDT loss/KD shapes, transcript/tokenizer alignment, gradient flow,
   pseudo-label prepass, checkpoint resume, and last-500-step joint unfreezing
   if enabled.
5. Profile a 100-step pilot for memory, wall time, and cost; only then launch
   10k–30k steps and measure offline forgetting/streaming WER.
6. Prove merged `.nemo` save/reload and pre/post-merge parity.
7. Replace the explicit ONNX stub with cache-aware export, quantize, and pass
   every single-model/OASR/AA/CPU gate above. Until then, **no streaming ONNX,
   accuracy, RTF, or eligibility claim exists**.
