#!/usr/bin/env bash
# Supervisor: run/resume one H6-S seed until TARGET optimizer steps completed (all rounds saved).
# Usage: bash run_seed.sh SEED [OUT] [TARGET] [LOG] [GRAPH] [COUNTER_MODE] [COUNTER_POS_MODE]
set -u
cd "$(dirname "$0")"
PY=${PY:-/ship-ai/comfyui/venv/bin/python}
SEED=${1:-20261219}
OUT=${2:-results/h6s_seed${SEED}.pt}
TARGET=${3:-20000}
LOG=${4:-logs/h6s_seed${SEED}.log}
GRAPH=${5:-hypercube}
CM=${6:-q6}
CPM=${7:-learned}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in 1 2 3 4 5 6 7 8; do
  steps=$($PY -c "import json,os;p='${OUT%.pt}_train.json';print(json.load(open(p))['steps'] if os.path.exists(p) else 0)" 2>/dev/null || echo 0)
  if [ "$steps" -ge "$TARGET" ]; then echo "[supervisor] DONE steps=$steps target=$TARGET"; break; fi
  echo "[supervisor] attempt $attempt steps=$steps" >> "$LOG"
  $PY train_h6s.py --seed $SEED --resume --graph $GRAPH --counter_mode $CM --counter_pos_mode $CPM --log_every 500 --out "$OUT" >> "$LOG" 2>&1
  sleep 2
done
