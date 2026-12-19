#!/bin/bash
# H2-hotfixed2 v4 training: pairs (base,hc) then (hc_rand,nomem)
set -e
cd /ship-ai/Hydrogen/h2-hotfixed2/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
export HIP_VISIBLE_DEVICES=0
PAIR1=${1:-base,hc}
PAIR2=${2:-hc_rand,nomem}
run_pair() {
  local pids=()
  IFS=,; for name in $1; do
    echo "START v4_${name} $(date -u +%H:%M:%S)"
    $PY train_trial.py --config configs_v4_${name}.json --out runs/v4_${name} > runs/v4_${name}.log 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait $pid || echo "WARN pid $pid rc=$?"; done
  echo "PAIR DONE $1 $(date -u +%H:%M:%S)"
}
run_pair "$PAIR1"
run_pair "$PAIR2"
echo "ALL DONE $(date -u +%H:%M:%S)"
