#!/bin/bash
# usage: run_noise.sh OUT_DIR: v0.2's decoder with a noise branch added (fresh white noise shaped by the
# network; the only output in unvoiced frames), fine-tuned for 60,000 steps with the phase terms on
# voiced stretches only, then takes.py (is it still too regular at phrase ends?) and metrics.
set -euo pipefail
out=$1; mkdir -p "$out"
py=$PWD/.venv/bin/python
corpus=$GPUC_DATA_DIR/kokoro-vocos-front-ml
root=$PWD
cd experiments/vocos
out=../../$out
[ -f "$out/noise.metrics.json" ] || $py train.py "$corpus/train" "$corpus/val" "$out/noise.pt" 60000 \
    "{\"init\":\"$root/ckpt/distilled-front-512.pt\",\"lr\":2e-4,\"model\":{\"noise\":true},\"phase_voiced_only\":true,\"loss\":{\"msmel\":1,\"stft\":1,\"phase\":1,\"cplx\":1}}" > "$out/noise.out" 2>&1
$py takes.py "$root/ckpt/data/english-val.jsonl" "$root/ckpt/front-ml-te-audio.pt" "$root/ckpt/front-ml-frame_side.pt" "$out/noise.takes.json" 60 2 "$out/noise.pt" | grep SUMMARY
grep -h METRICS "$out"/*.out || true
