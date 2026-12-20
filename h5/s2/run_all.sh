#!/usr/bin/env bash
# H5-S v2 clean-room reproduction (host ship@192.168.2.204; ROCm torch at /ship-ai/comfyui/venv/bin/python).
# Usage: bash run_all.sh [full|eval|export|all]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/ship-ai/comfyui/venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODE=${1:-all}

if [ "$MODE" = "full" ] || [ "$MODE" = "all" ]; then
  echo '== H5-S v2: 3 seeds x 4 rounds x 5000 steps x B512 = 10,240,000 trajectories/seed (char 4.096M, reg 4.096M, ir 2.048M) =='
  for S in 20261219 20261220 20261221; do
    bash run_seed.sh $S results/h5s_v2_seed${S}.pt 20000 logs/h5s_v2_seed${S}.log &
  done
  wait
  echo '== Transformer baselines (one-shot attention, new weights): char/reg 8000 steps=4.096M; ir 4000 steps=2.048M =='
  bash run_tf_rest.sh
fi

if [ "$MODE" = "eval" ] || [ "$MODE" = "all" ]; then
  echo '== evaluation (n=2048 per condition; eval seed 20261220) =='
  $PY eval_h5s_v2.py --ckpt 'results/h5s_v2_seed*.pt' --out results/eval_h5s_v2.json --n 2048
  $PY test_api.py --ckpt results/h5s_v2_seed20261219.pt
  $PY execute.py --ckpt results/h5s_v2_seed20261219.pt --example
  $PY summarize.py --h5s results/eval_h5s_v2.json --tf_glob 'results/tf_{task}_seed*.json' --out results/summary.json
  $PY make_report.py
fi

if [ "$MODE" = "export" ] || [ "$MODE" = "all" ]; then
  echo '== export weights + deterministic reference dump (CPU fp32) from seed 20261219 =='
  $PY export_h5s_v2.py --ckpt results/h5s_v2_seed20261219.pt --out_prefix results/h5s_v2_weights --ref_out results/ref_dump.json
fi