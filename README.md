# FROST-ASR (frost-asr)

Frozen-weight Reflow Overlay for Streaming Transcription — **research prototype,
falsification-first**. This repo is isolated from the prior session's work
(`Desktop\stt-inference\` locally, `~/stt-research/` on the VM); nothing here
modifies those trees or any original checkpoint weights.

## Status (honest maturity)

**Phase 0–1 in progress.** No streaming engine exists yet. The first job is to
test the load-bearing assumption of the blueprint
(`FROST_ASR_Research_Blueprint.md`, 2026-12-13): *do frozen, globally-contextual
encoders tolerate partial context with sparse repair?* If the Phase-1 kill
criteria fire, `frozen_reflow` is abandoned for that model and the gated
adaptation track (cache-aware fine-tune, see prior `RESEARCH_NEMO_INDIC_STREAMING.md`)
becomes the path. See `docs/ENVIRONMENT_AUDIT.md`.

Evidence labels used everywhere: `MEASURED-LOCAL` (reproduced here),
`PRIOR-MEASURED` (earlier VM session reports, not yet re-run),
`PUBLISHED-REPORTED`, `HYPOTHESIS`, `UNKNOWN` / `BLOCKED`.

## Layout

- `frost/` — stdlib-only core contracts (`types.py`) + WER/CER (`wer.py`)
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
