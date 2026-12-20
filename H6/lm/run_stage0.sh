#!/bin/bash
set -e
BASE=/ship-ai/Hydrogen/h6/lm
DATA=$BASE/data
S0=$BASE/stage0
mkdir -p $S0
PY=/ship-ai/comfyui/venv/bin/python
for seed in 20261220 20261221 20261222; do
  echo "=== H6 seed $seed $(date -u +%H:%M:%S) ==="
  $PY $BASE/train_lm.py --device cuda --epochs 2 --batch 32 --seq 64 --lr 2e-3 --steps 2 --max-train-bytes 800000 --max-val-bytes 160000 --seed $seed --data-dir $DATA --out-dir $S0/h6_$seed > $S0/h6_$seed.log 2>&1
  echo "done h6 $seed $(date -u +%H:%M:%S)"
done
for seed in 20261220 20261221 20261222; do
  echo "=== TF seed $seed $(date -u +%H:%M:%S) ==="
  $PY $BASE/train_baseline.py --device cuda --epochs 2 --batch 32 --seq 64 --lr 2e-3 --max-train-bytes 800000 --max-val-bytes 160000 --seed $seed --data-dir $DATA --out-dir $S0/tf_$seed > $S0/tf_$seed.log 2>&1
  echo "done tf $seed $(date -u +%H:%M:%S)"
done
echo ALL_STAGE0_DONE $(date -u +%H:%M:%S)
