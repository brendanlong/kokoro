#!/bin/bash
# usage: run_regular.sh OUT_DIR: why is v0.2's decoder more regular than Kokoro's at phrase ends when the
# English-only decoder of 28 November was not? takes.py on the same 60 English passages for
#   original   the multilingual decoder trained on the original front's inputs, behind the original front
#   english    the English-only decoder behind the English-only front (as measured before on CPU)
#   scratch    a decoder trained from nothing for 60,000 steps on English crops only, behind the
#              multilingual front: the English-only recipe with v0.2's front
set -euo pipefail
out=$1; mkdir -p "$out"
py=$PWD/.venv/bin/python
corpus=$GPUC_DATA_DIR/kokoro-vocos-front-ml
c=$PWD/ckpt
cd experiments/vocos
out=../../$out
takes() { $py takes.py "$c/data/english-val.jsonl" "$1" "$2" "$out/$4.takes.json" 60 2 "$3" | grep SUMMARY; }
takes - - "$c/original-front-512.pt" original
takes "$c/english-te-audio.pt" "$c/english-bf-v1.pt" "$c/english-both-sub3.pt" english
[ -f "$out/scratch.metrics.json" ] || $py train.py "$corpus/train" "$corpus/val" "$out/scratch.pt" 60000 \
    '{"model":{"head":"both","full_band":true,"sub":3},"lang_weights":{"e":0,"f":0,"h":0,"i":0,"j":0,"p":0,"z":0},"loss":{"msmel":1,"stft":1,"phase":1,"cplx":1}}' > "$out/scratch.out" 2>&1
takes "$c/front-ml-te-audio.pt" "$c/front-ml-frame_side.pt" "$out/scratch.pt" scratch
