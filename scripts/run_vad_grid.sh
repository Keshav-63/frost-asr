#!/bin/bash
cd ~/frost-asr || exit 1
HI=~/stt-research/data/bench/long10_hi.wav
HIREFS=~/stt-research/data/bench/long10_hi_refs.json
HA=~/stt-research/data/bench/long10_hiacc.wav
HAREFS=~/stt-research/data/bench/long10_hiacc_refs.json
ls -la "$HI" "$HA"
run() {
  name=$1; wav=$2; refs=$3; shift 3
  echo "=== $name ==="
  PYTHONPATH=$HOME/frost-asr timeout 900 ~/stt-research/venv/bin/python experiments/vad_hybrid.py --wav-file "$wav" --refs "$refs" "$@" --out "results/vad_${name}.json" 2>&1 | grep -E "SUMMARY|segments"
}
run hi_ms03 "$HI" "$HIREFS" --min-silence-s 0.3
run hi_ms08 "$HI" "$HIREFS" --min-silence-s 0.8
run hi_pad04 "$HI" "$HIREFS" --pad-s 0.4
run hi_minsp08 "$HI" "$HIREFS" --min-speech-s 0.8
run hiacc_base "$HA" "$HAREFS"
echo GRID2_DONE
