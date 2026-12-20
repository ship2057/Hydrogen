#!/usr/bin/env bash
# Run remaining Transformer baselines sequentially (skips existing JSONs).
# char/reg: 8000 steps x B512 = 4.096M trajectories; ir: 4000 steps x B512 = 2.048M (matches H5-S IR budget).
set -u
cd "$(dirname "$0")"
PY=${PY:-/ship-ai/comfyui/venv/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for spec in "char 20261220" "reg 20261220" "ir 20261220" "char 20261221" "reg 20261221" "ir 20261221"; do
  set -- $spec; T=$1; S=$2
  if [ -f "results/tf_${T}_seed${S}.json" ]; then echo "skip tf_${T}_seed${S}" >> logs/tf_rest.log; continue; fi
  STEPS=8000; if [ "$T" = "ir" ]; then STEPS=4000; fi
  echo "start tf_${T}_seed${S} steps=$STEPS $(date -u +%H:%M:%S)" >> logs/tf_rest.log
  $PY train_tf_baseline.py --task $T --seed $S --steps $STEPS --log_every 2000 --out results/tf_${T}_seed${S}.pt >> logs/tf_${T}_seed${S}.log 2>&1
  echo "end tf_${T}_seed${S} $(date -u +%H:%M:%S)" >> logs/tf_rest.log
done
echo "[tf_rest] ALL DONE $(date -u +%H:%M:%S)" >> logs/tf_rest.log