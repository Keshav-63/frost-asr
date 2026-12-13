# FROST-ASR (frost-asr)

Frozen-weight Reflow Overlay for Streaming Transcription — **research prototype,
falsification-first**. This repo is isolated from the prior session's work
(`Desktop\stt-inference\` locally, `~/stt-research/` on the VM); nothing here
modifies those trees or any original checkpoint weights.

## Status (honest maturity)

**Phase 0–1 done (partial); engine v1 built; Phase 3 (reflow) gated.**
`FrostASR` session API exists (`frost/engine.py`, see `docs/ENGINE_V1.md`):
native-streaming sherpa routes commit word-by-word encode-once; the Indic
route is an honestly-labelled `blackbox_window` (prefix re-decode, replay
counted) — **not** frozen encode-once conversion.
Phase-1 results (`docs/PHASE1_FALSIFICATION.md`, MEASURED-LOCAL on the VM):
IndicConformer offline RTF is only 0.09@1 thread but naive chunking collapses
WER 49%→84% (MUCS×20); Whisper-base deepest-layer history changes >1% for
96.8% of positions after one 320 ms append — sparse repair at strict ε is
falsified for that class. Indic per-layer density + normalisation ablation
The gated `.nemo` has since been obtained (VM, SHA-verified) and a manual
torch replica validated against the sherpa export (per-layer corr ≥0.994).
IndicConformer frozen streaming is **falsified** on three grounds (density
100% deep, stale H=4 s still +20% rel WER, causal normalization +16–18% rel
alone). A Whisper-tiny stale-horizon test shows assembly-form horizon repair
survives at H=2 s, but per-layer tail freezing fails (+32% rel) and Whisper's
pad tax caps savings. Next: Kaggle cache-aware adaptation track for Indic
(runbook in prior-session research notes) using this replica as validator.

Evidence labels used everywhere: `MEASURED-LOCAL` (reproduced here),
`PRIOR-MEASURED` (earlier VM session reports, not yet re-run),
`PUBLISHED-REPORTED`, `HYPOTHESIS`, `UNKNOWN` / `BLOCKED`.

## Layout

- `frost/` — core contracts (`types.py`), WER/CER (`wer.py`), evidence gate (`emission.py`), sherpa session engine (`engine.py`, lazy deps)
- `scripts/run_demo.py` — feed a wav through `FrostASR` in chunks, print events/metrics
- `experiments/indic_arms.py` — IndicConformer sherpa WER arms (VM): offline / naive-chunk / sliding-window
- `experiments/probe_density_whisper.py` — per-layer repair-density probe on a Whisper encoder (VM)
- `scripts/audit_vm.py` — read-only VM audit → `artifacts/model_inventory.json`, `results/environment.json`
- `scripts/seed_historical.py` — seeds `results/historical_baselines.csv` from REPORT_V18 / RUNBOOK
- `tests/test_core.py` — stdlib unittest (no deps)

## Quick start (local, no deps)

```powershell
cd frost-asr
python -m unittest discover -s tests -v
python scripts\seed_historical.py
```

## VM audit (read-only)

Connection comes from env vars — never hard-code secrets:

```powershell
$env:FROST_VM_HOST="<host>"; $env:FROST_VM_USER="keshav"; $env:FROST_VM_KEY="$env:USERPROFILE\.ssh\<key>.pem"
python scripts\audit_vm.py
```

## Phase-1 experiments (on VM `~/stt-research/venv`)

```bash
# Indic arms (MUCS bench x20, 1 thread to match REPORT_V18 conditions)
PYTHONPATH=$PWD python experiments/indic_arms.py \
  --wav-dir ~/stt-research/data/bench/mucs --refs ~/stt-research/data/bench/mucs_refs.json \
  --model ~/stt-research/models/parismita/hi/model.int8.onnx \
  --tokens ~/stt-research/models/parismita/tokens.txt \
  --limit 20 --threads 1 --out results/indic_arms_mucs20_t1.json

# Density probe: tiny (smoke) then base
python experiments/probe_density_whisper.py --model openai/whisper-tiny \
  --wav-dir ~/stt-research/data/bench/monsoon --limit 2 --out results/probe_tiny.json
python experiments/probe_density_whisper.py --model openai/whisper-base \
  --wav-dir ~/stt-research/data/bench/monsoon --limit 5 --out results/probe_base.json
```

## Kill criteria for `frozen_reflow` (pre-registered, Phase 1)

Any one → reflow premise rejected for that model, pivot per plan:
dense change (>80% old frames beyond ε=1% rel-L2 at deep layers after 320 ms append),
stale-cache relative WER degradation >50%, >40% repair budget needed for +10% rel-WER,
offline RTF ≥ 1 on target hardware, or utterance-normalisation substitution alone busts WER.

## Known blockers

- IndicConformer `.nemo` (gated) is **not on the VM** and NeMo is not installed →
  per-layer Indic density + normalisation ablation need Kaggle (see audit doc).
- VM disk is tight (~4.8 GB free): check before any large download.
- FLEURS test split must stay sealed; tuning/dev uses MUCS bench + validation split.
