#!/usr/bin/env bash
# Supervisor: run/resume one H5-S v2 seed until TARGET optimizer steps completed (all rounds saved).
set -u
cd "$(dirname "$0")"
PY=${PY:-/ship-ai/comfyui/venv/bin/python}
SEED=${1:-20261219}
OUT=${2:-results/h5s_v2_seed${SEED}.pt}
TARGET=${3:-20000}
LOG=${4:-logs/h5s_v2_seed${SEED}.log}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in 1 2 3 4 5 6 7 8; do
  steps=$($PY -c "import json,os;p='${OUT%.pt}_train.json';print(json.load(open(p))['steps'] if os.path.exists(p) else 0)" 2>/dev/null || echo 0)
  if [ "$steps" -ge "$TARGET" ]; then echo "[supervisor] DONE steps=$steps target=$TARGET"; break; fi
  echo "[supervisor] attempt $attempt steps=$steps" >> "$LOG"
  $PY train_h5s_v2.py --seed $SEED --resume --log_every 500 --out "$OUT" >> "$LOG" 2>&1
  sleep 2
done