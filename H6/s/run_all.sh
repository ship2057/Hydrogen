#!/usr/bin/env bash
# H6-S v0.1 true-Q7 hypercube reproduction (host ship@192.168.2.204; ROCm torch at /ship-ai/comfyui/venv/bin/python).
# Usage: bash run_all.sh [train|snake|snake_none|random|eval|all]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/ship-ai/comfyui/venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${1:-all}

if [ "$MODE" = "train" ] || [ "$MODE" = "all" ]; then
  echo '== H6-S: hypercube Q7, 3 seeds x 4 rounds x 5000 steps x B512 = 10,240,000 trajectories/seed (char 4.096M, reg 4.096M, ir 2.048M) =='
  for S in 20261219 20261220 20261221; do
    bash run_seed.sh $S results/h6s_seed${S}.pt 20000 logs/h6s_seed${S}.log hypercube &
  done
  wait
fi

if [ "$MODE" = "snake_none" ] || [ "$MODE" = "all" ]; then
  echo '== H6-S snake33 counter mode with no counter position embedding (uniform cells; 33-cell induced path in Q7) =='
  for S in 20261219 20261220 20261221; do
    bash run_seed.sh $S results/h6s_snake_none_seed${S}.pt 20000 logs/h6s_snake_none_seed${S}.log hypercube snake33 none &
  done
  wait
fi

if [ "$MODE" = "random" ] || [ "$MODE" = "all" ]; then
  echo '== H6-S random 7-regular graph ablation (same N=128, degree 7, same params/budget; 3 seeds, or 1 if NORANDOM=1) =='
  if [ "${NORANDOM:-0}" = "1" ]; then
    bash run_seed.sh 20261219 results/h6s_random_seed20261219.pt 20000 logs/h6s_random_seed20261219.log random
  else
    for S in 20261219 20261220 20261221; do
      bash run_seed.sh $S results/h6s_random_seed${S}.pt 20000 logs/h6s_random_seed${S}.log random &
    done
    wait
  fi
fi

if [ "$MODE" = "snake" ] || [ "$MODE" = "all" ]; then
  echo '== H6-S snake33 counter mode (33-cell induced path in Q7; same Q7 adjacency/params/budget) =='
  if [ "${NOSNAKE:-0}" = "1" ]; then
    bash run_seed.sh 20261219 results/h6s_snake_seed20261219.pt 20000 logs/h6s_snake_seed20261219.log hypercube snake33
  else
    for S in 20261219 20261220 20261221; do
      bash run_seed.sh $S results/h6s_snake_seed${S}.pt 20000 logs/h6s_snake_seed${S}.log hypercube snake33 &
    done
    wait
  fi
fi

if [ "$MODE" = "eval" ] || [ "$MODE" = "all" ]; then
  echo '== evaluation (n=2048 per condition; eval seed 20261220) =='
  $PY test_topology.py --out results/test_topology.json
  $PY eval_h6s.py --ckpt 'results/h6s_seed*.pt' --out results/eval_h6s.json --n 2048
  if ls results/h6s_random_seed*.pt >/dev/null 2>&1; then
    $PY eval_h6s.py --ckpt 'results/h6s_random_seed*.pt' --out results/eval_h6s_random.json --n 2048
  fi
  if ls results/h6s_snake_seed*.pt >/dev/null 2>&1; then
    $PY eval_h6s.py --ckpt 'results/h6s_snake_seed*.pt' --out results/eval_h6s_snake.json --n 2048
  fi
  if ls results/h6s_snake_none_seed*.pt >/dev/null 2>&1; then
    $PY eval_h6s.py --ckpt 'results/h6s_snake_none_seed*.pt' --out results/eval_h6s_snake_none.json --n 2048
  fi
  $PY test_api.py --ckpt results/h6s_seed20261219.pt
  $PY execute.py --ckpt results/h6s_seed20261219.pt --example
fi
