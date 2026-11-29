#!/bin/bash
# usage: run_buzz.sh OUT_DIR: two tries at the buzz v0.2's decoder has at phrase ends (where pitch is
# lowest and Kokoro itself is least steady), each from ckpt/distilled-front-512.pt on the corpus
# behind the multilingual front, with err_by_pitch.py before and after:
#   emphasis     40,000 more steps of stage one with 60% of crops placed on a phrase end
#   adversarial  16,000 steps of train_adv.py (critics, the same spectral terms)
set -euo pipefail
out=$1; mkdir -p "$out"
py=$PWD/.venv/bin/python
corpus=$GPUC_DATA_DIR/kokoro-vocos-front-ml
init=$PWD/ckpt/distilled-front-512.pt
loss='"loss":{"msmel":1,"stft":1,"phase":1,"cplx":1}'
cd experiments/vocos
check() { $py err_by_pitch.py "$corpus/val" "$1" "$2" | grep -E "^(phrase end|elsewhere|unvoiced|pitch [0-9-]+ Hz) [^|]*\{" ; }
out=../../$out
[ -f "$out/v02.err.json" ] || check "$init" "$out/v02.err.json"
[ -f "$out/emphasis.metrics.json" ] || $py train.py "$corpus/train" "$corpus/val" "$out/emphasis.pt" 40000 \
    "{\"init\":\"$init\",\"lr\":1e-4,\"phrase_end_share\":0.6,$loss}" > "$out/emphasis.out" 2>&1
check "$out/emphasis.pt" "$out/emphasis.err.json"
$py train_adv.py "$corpus/train" "$corpus/val" "$init" "$out/adversarial.pt" 16000 "{$loss}" > "$out/adversarial.out" 2>&1
check "$out/adversarial.pt" "$out/adversarial.err.json"
grep -h METRICS "$out"/*.out || true
