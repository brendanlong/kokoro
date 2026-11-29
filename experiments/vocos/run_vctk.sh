#!/bin/bash
# usage: run_vctk.sh OUT_DIR: critics that learn what speech is from real recordings (VCTK), not from
# Kokoro's audio. From ckpt/distilled-front-512.pt, 8,000 steps of train_adv.py twice (it runs at about 2 s a step on the 3060 Ti): with half
# of the critics' real examples from VCTK, and with all of them. run_buzz.sh's "adversarial" is the
# same thing with none, for 16,000. err_by_pitch.py after each.
set -euo pipefail
out=$1; mkdir -p "$out"
py=$PWD/.venv/bin/python
corpus=$GPUC_DATA_DIR/kokoro-vocos-front-ml
vctk=$GPUC_DATA_DIR/vctk-24k
init=$PWD/ckpt/distilled-front-512.pt
cd experiments/vocos
[ -f "$vctk/index.json" ] || { $py prep_vctk.py "$vctk" && rm -f "$vctk/VCTK-Corpus-0.92.zip"; }
out=../../$out
for share in 0.5 1.0; do
    name=vctk-$share
    [ -f "$out/$name.metrics.json" ] || $py train_adv.py "$corpus/train" "$corpus/val" "$init" "$out/$name.pt" 8000 \
        "{\"loss\":{\"msmel\":1,\"stft\":1,\"phase\":1,\"cplx\":1},\"real\":\"$vctk\",\"real_share\":$share}" > "$out/$name.out" 2>&1
    $py err_by_pitch.py "$corpus/val" "$out/$name.pt" "$out/$name.err.json" | grep -E "^(phrase end|elsewhere|unvoiced) [^|]*\{"
done
grep -h METRICS "$out"/*.out || true
