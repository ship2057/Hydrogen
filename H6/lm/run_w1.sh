#!/bin/bash
set -e
BASE=/ship-ai/Hydrogen/h6/lm
S=$BASE/stage4_w1
mkdir -p $S
for seed in 20261220 20261221 20261222; do
  echo "=== w1gate 800KB seed $seed $(date -u +%H:%M:%S) ==="
  /ship-ai/comfyui/venv/bin/python $BASE/train_w1.py --device cuda --epochs 2 --batch 32 --seq 64 --lr 2e-3 --steps 2 --max-train-bytes 800000 --max-val-bytes 160000 --seed $seed --data-dir $BASE/data --out-dir $S/small_$seed > $S/small_$seed.log 2>&1
done
echo W1GATE_DONE $(date -u +%H:%M:%S)
