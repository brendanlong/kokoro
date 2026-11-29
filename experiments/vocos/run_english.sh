#!/bin/bash
# usage: run_english.sh OUT_DIR: is v0.2's decoder too regular at phrase ends because English became a
# third of its training audio? 40,000 more stage-one steps from ckpt/distilled-front-512.pt with
# English crops four times likelier (about two thirds English), then takes.py (periodicity at
# phrase ends against Kokoro's decoder, English) and metrics.py's per-language numbers, before and after.
set -euo pipefail
out=$1; mkdir -p "$out"
py=$PWD/.venv/bin/python
corpus=$GPUC_DATA_DIR/kokoro-vocos-front-ml
init=$PWD/ckpt/distilled-front-512.pt
root=$PWD
cd experiments/vocos
out=../../$out
takes() { $py takes.py "$root/ckpt/data/english-val.jsonl" "$root/ckpt/front-ml-te-audio.pt" "$root/ckpt/front-ml-frame_side.pt" "$2" 60 2 "$1" | grep SUMMARY; }
[ -f "$out/v02.takes.json" ] || takes "$init" "$out/v02.takes.json"
[ -f "$out/english.metrics.json" ] || $py train.py "$corpus/train" "$corpus/val" "$out/english.pt" 40000 \
    "{\"init\":\"$init\",\"lr\":1e-4,\"lang_weights\":{\"a\":4,\"b\":4},\"loss\":{\"msmel\":1,\"stft\":1,\"phase\":1,\"cplx\":1}}" > "$out/english.out" 2>&1
takes "$out/english.pt" "$out/english.takes.json"
grep -h METRICS "$out"/*.out || true
