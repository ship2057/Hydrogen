#!/usr/bin/env bash
# H5-R clean-room reproduction script. Run on host: ship@192.168.2.201
# Python with ROCm torch: /ship-ai/comfyui/venv/bin/python
set -euo pipefail
cd /ship-ai/Hydrogen/h5/r
PY=/ship-ai/comfyui/venv/bin/python

# 0) data/tokenizer/parser self-check (no eval leakage, 0 OOV tokens)
$PY data_gen.py

# 1) H5-R (program router), 3 seeds (d=128, 2+2 layers, new weights)
for SEED in 20261219 20261220 20261221; do
  $PY train_h5_r.py --mode program --seed $SEED --steps 6000 --batch 256 --lr 1e-3 \
    --warmup 200 --eval_every 2000 --eval_n 512 --log_every 1000 \
    --out results/h5_r_seed${SEED}.pt > logs/h5_r_seed${SEED}.log 2>&1
done

# 2) No-H5-R baseline: direct-answer seq2seq (prompt -> final registers, bypasses H5-R and H5-S)
for SEED in 20261219 20261220 20261221; do
  $PY train_h5_r.py --mode direct --seed $SEED --steps 12000 --batch 256 --lr 1e-3 \
    --warmup 200 --eval_every 2000 --eval_n 512 --log_every 1000 \
    --out results/h5_direct_seed${SEED}.pt > logs/h5_direct_seed${SEED}.log 2>&1
done

# 3) End-to-end evaluation: H5-R -> H5-S, ablations, controls (n=4096 per split, eval seed 20261220)
$PY eval_h5_r.py \
  --program_glob 'results/h5_r_seed*.pt' \
  --direct_glob 'results/h5_direct_seed*.pt' \
  --n 4096 --data_seed 20261220 --out results/h5_r_eval.json
