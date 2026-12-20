#!/bin/bash
set -e
BASE=/ship-ai/Hydrogen/h6/lm
S0=$BASE/stage0
mkdir -p $S0
for seed in 20261220 20261221 20261222; do
  echo "=== GRU seed $seed $(date -u +%H:%M:%S) ==="
  /ship-ai/comfyui/venv/bin/python $BASE/train_baseline.py --device cuda --arch gru --epochs 2 --batch 32 --seq 64 --lr 2e-3 --max-train-bytes 800000 --max-val-bytes 160000 --seed $seed --data-dir $BASE/data --out-dir $S0/gru_$seed > $S0/gru_$seed.log 2>&1
done
echo GRU_DONE $(date -u +%H:%M:%S)
