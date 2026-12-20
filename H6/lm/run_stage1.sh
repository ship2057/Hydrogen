#!/bin/bash
set -e
BASE=/ship-ai/Hydrogen/h6/lm
DATA=$BASE/data
S1=$BASE/stage1
mkdir -p $S1
PY=/ship-ai/comfyui/venv/bin/python
echo "=== H6 full 395k 1ep $(date -u +%H:%M:%S) ==="
$PY $BASE/train_lm.py --device cuda --epochs 1 --batch 32 --seq 64 --lr 2e-3 --steps 2 --max-train-bytes 0 --max-val-bytes 0 --seed 20261220 --data-dir $DATA --out-dir $S1/full_h6_395k > $S1/full_h6_395k.log 2>&1
echo "=== TF full 380k 1ep $(date -u +%H:%M:%S) ==="
$PY $BASE/train_baseline.py --device cuda --epochs 1 --batch 32 --seq 64 --lr 2e-3 --max-train-bytes 0 --max-val-bytes 0 --seed 20261220 --data-dir $DATA --out-dir $S1/full_tf_380k > $S1/full_tf_380k.log 2>&1
echo "=== H6 D256 1.4M 1ep 800KB $(date -u +%H:%M:%S) ==="
$PY $BASE/train_lm.py --device cuda --epochs 1 --batch 32 --seq 64 --lr 1.5e-3 --steps 2 --d 256 --hid 512 --max-train-bytes 800000 --max-val-bytes 160000 --seed 20261220 --data-dir $DATA --out-dir $S1/d256_h6_1400k > $S1/d256_h6_1400k.log 2>&1
echo "=== TF D256 1.4M 1ep 800KB $(date -u +%H:%M:%S) ==="
$PY $BASE/train_baseline.py --device cuda --epochs 1 --batch 32 --seq 64 --lr 1.5e-3 --d 256 --ff 512 --layers 2 --nhead 8 --max-train-bytes 800000 --max-val-bytes 160000 --seed 20261220 --data-dir $DATA --out-dir $S1/d256_tf_1400k > $S1/d256_tf_1400k.log 2>&1
echo ALL_STAGE1_DONE $(date -u +%H:%M:%S)
