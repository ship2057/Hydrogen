#!/bin/bash
set -e
BASE=/ship-ai/Hydrogen/h6/lm
S=$BASE/stage3_addr
mkdir -p $S
for seed in 20261220 20261221 20261222; do
  echo "=== addr 800KB seed $seed $(date -u +%H:%M:%S) ==="
  /ship-ai/comfyui/venv/bin/python $BASE/train_addr.py --device cuda --epochs 2 --batch 32 --seq 64 --lr 2e-3 --steps 2 --topk 8 --max-train-bytes 800000 --max-val-bytes 160000 --seed $seed --data-dir $BASE/data --out-dir $S/small_$seed > $S/small_$seed.log 2>&1
done
for seed in 20261220 20261221 20261222; do
  echo "=== addr full seed $seed $(date -u +%H:%M:%S) ==="
  /ship-ai/comfyui/venv/bin/python $BASE/train_addr.py --device cuda --epochs 1 --batch 32 --seq 64 --lr 2e-3 --steps 2 --topk 8 --max-train-bytes 0 --max-val-bytes 0 --seed $seed --data-dir $BASE/data --out-dir $S/full_$seed > $S/full_$seed.log 2>&1
done
echo ADDR_DONE $(date -u +%H:%M:%S)
